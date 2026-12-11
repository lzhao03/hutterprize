from pathlib import Path
import json, math
import numpy as np
import torch
from scipy.optimize import minimize
from src.kernels.turing.inkling_bookend_moe import bench
from codec import cdf,encode,Decoder

out=Path(__file__).resolve().parent
root=out.parents[3]
cp=torch.load(out.parent/'epoch-10/latest.pt',map_location='cpu',weights_only=True)
d=Path(cp['result']['dataset']).parent
meta=json.loads((d/'dataset.json').read_text())
raw=(root/'data/enwik9')
with raw.open('rb') as f:f.seek(45547145); text=f.read(2129)
ids=np.memmap(d/'train.u16',mode='r',dtype='<u2'); lens=np.asarray(meta['token_byte_lengths'])
pos=0
for first in range(0,len(ids),1<<20):
    edges=np.r_[0,lens[ids[first:first+(1<<20)]].cumsum()]
    if pos+edges[-1]>45547145:
        j=int(np.searchsorted(edges,45547145-pos));assert pos+edges[j]==45547145
        y=np.array(ids[first+j:first+j+1024],dtype=np.int64);break
    pos+=edges[-1]
assert lens[y].sum()==2129
vocab=json.loads((d/'tokenizer.json').read_text())['model']['vocab']
chars=list(range(33,127))+list(range(161,173))+list(range(174,256))
inv={chr(i):i for i in chars}
inv.update({chr(256+j):i for j,i in enumerate(sorted(set(range(256))-set(chars)))})
pieces=[b'']*len(vocab)
for token,i in vocab.items():
    if lens[i]:pieces[i]=bytes(inv[c] for c in token)
assert b''.join(pieces[i] for i in y)==text
# Fixed feature definitions shared by encoder and decoder. The 26 features
# correspond to an ASCII token's final letter. No word list is transmitted.
def features(b):
    t=b.strip();last=t[-1:].lower()
    return [math.log2(max(1,len(b))), b.startswith(b' '), t.isalpha(), t.istitle(),
            t.isdigit(), b"'" in b, any(c>=128 for c in b), *[last==bytes([c]) for c in range(97,123)]]
F=np.array([features(b) for b in pieces],dtype=np.float64)
torch.backends.cuda.matmul.allow_fp16_accumulation=False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
arm=bench.BenchmarkArm('moe',{'config':cp['config']},'cutlass_gelu',fused_anvil=True,compile_loss=False,
                      compile_spectral=False,total_steps=cp['result']['global_updates'],loss_reduction='sum',turing_depth_reads=True)
arm.model.load_state_dict(cp['model']); del cp
arm.model.eval();arm.model.set_fast_scoring(True)

@torch.inference_mode()
def prediction(x,i):
    with torch.autocast('cuda',dtype=torch.float16,cache_enabled=False):
        return arm.model(x)[0,i].float().cpu().numpy().astype(np.float64)

def empty():
    return torch.full((1,1024),meta['bos_id'],dtype=torch.long,device='cuda')

# Fit the circular starting position on the window. Charge two bytes for it.
@torch.inference_mode()
def search():
    ranks=[]
    for start in range(0,len(y),16):
        yy=np.stack([np.roll(y,-i) for i in range(start,start+16)])
        t=torch.tensor(yy,device='cuda');x=torch.full_like(t,meta['bos_id']);x[:,1:]=t[:,:-1]
        with torch.autocast('cuda',dtype=torch.float16,cache_enabled=False):
            nats=torch.nn.functional.cross_entropy(arm.model(x).float().flatten(0,1),t.flatten(),reduction='none').reshape_as(t).sum(1)
        ranks.extend(nats.tolist())
    return int(np.argmin(ranks))
shift=search()
target=np.roll(y,-shift)
print('best shift',shift,flush=True)
x=empty();intervals=[]
for i,t in enumerate(target):
    l=prediction(x,i);c=cdf(np.exp(l-l.max()));t=int(t)
    intervals.append((int(c[t]),int(c[t+1]-c[t])))
    if i+1<len(target):x[0,i+1]=t
frame=bytes([5])+len(target).to_bytes(2,'little')+shift.to_bytes(2,'little')+encode(intervals)
(out/'rotate.rans').write_bytes(frame)
frame=(out/'rotate.rans').read_bytes();n=int.from_bytes(frame[1:3],'little');key=int.from_bytes(frame[3:5],'little')
x=empty();seq=[];dec=Decoder(frame[5:])
for i in range(n):
    l=prediction(x,i);t=dec.next(cdf(np.exp(l-l.max())));seq.append(t)
    if i+1<n:x[0,i+1]=t
dec.finish()
assert b''.join(pieces[t] for t in np.roll(seq,key))==text
print('bytes',len(frame),'round trip verified',flush=True)
