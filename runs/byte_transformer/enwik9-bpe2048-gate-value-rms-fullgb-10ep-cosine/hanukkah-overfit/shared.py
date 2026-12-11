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

x=empty(); logits=[]
for i,t in enumerate(y):
    logits.append(prediction(x,i))
    if i+1<len(y):x[0,i+1]=int(t)
L=np.stack(logits); L-=L.max(1,keepdims=True)
def fit(dim):
    f=F[:,:dim]
    def objective(p):
        z=L*(1+p[0])+f@p[1:];z-=z.max(1,keepdims=True)
        exp=np.exp(z);s=exp.sum(1); loss=(np.log(s)-z[np.arange(len(y)),y]).sum()
        exp/=s[:,None];exp[np.arange(len(y)),y]-=1
        return loss,np.r_[(exp*L).sum(),exp.sum(0)@f]
    ans=minimize(objective,np.zeros(1+dim),jac=True,bounds=[(-.75,1.5)]+[(-4,4)]*dim,method='L-BFGS-B')
    return np.clip(np.rint(ans.x*24),-128,127).astype('i1')

def distribution(l,params):
    if len(params):
        p=params.astype(float)/24
        l=l*(1+p[0])+F[:,:len(p)-1]@p[1:]
    z=np.exp(l-l.max())
    return cdf(z)
results={}
modes=[None,0,2,7,F.shape[1]]
best=None
for mode,dim in enumerate(modes):
    params=fit(dim) if dim is not None else np.zeros(0,dtype='i1')
    intervals=[]
    for l,t in zip(L,y):
        c=distribution(l,params)
        intervals.append((int(c[t]),int(c[t+1]-c[t])))
    payload=encode(intervals)
    frame=bytes([mode])+len(y).to_bytes(2,'little')+params.tobytes()+payload
    results[str(dim)]=dict(frame=len(frame),params=len(params),payload=len(payload))
    if best is None or len(frame)<len(best):best=frame
print(results,flush=True)
(out/'shared.rans').write_bytes(best)
# Decode independently from a BOS-only buffer; no transmitted logits.
best=(out/'shared.rans').read_bytes();dim=modes[best[0]];n=int.from_bytes(best[1:3],'little');size=0 if dim is None else 1+dim
params=np.frombuffer(best[3:3+size],dtype='i1');dec=Decoder(best[3+size:]);decoded=[]
x=empty()
for i in range(n):
    t=dec.next(distribution(prediction(x,i),params));decoded.append(t)
    if i+1<n:x[0,i+1]=t
dec.finish()
assert b''.join(pieces[t] for t in decoded)==text
(out/'shared.json').write_text(json.dumps(results,indent=2))
print('Verified round trip.',flush=True)
