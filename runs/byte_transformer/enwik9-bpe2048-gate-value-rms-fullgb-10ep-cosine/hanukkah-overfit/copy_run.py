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
np.save(out/'window-logits.npy',L)
from copy_model import experiment
experiment(out,L,y,pieces,empty,prediction)
