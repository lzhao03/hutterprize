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
torch.backends.cuda.matmul.allow_fp16_accumulation=False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
arm=bench.BenchmarkArm('moe',{'config':cp['config']},'cutlass_gelu',fused_anvil=True,compile_loss=False,
                      compile_spectral=False,total_steps=cp['result']['global_updates'],loss_reduction='sum',turing_depth_reads=True)
arm.model.load_state_dict(cp['model']); del cp

import torch.nn.functional as F
model=arm.model
target=torch.from_numpy(y).cuda()[None,:]
x=torch.full_like(target,meta['bos_id'])
x[:,1:]=target[:,:-1]
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4,weight_decay=0)
scaler=torch.amp.GradScaler('cuda',init_scale=256.)
history=[]
for step in range(1201):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16,cache_enabled=False):
        z=model(x).float()
        loss=F.cross_entropy(z.flatten(0,1),target.flatten())
    hits=(z.detach().argmax(-1)==target).sum().item()
    if step%25==0 or hits==1024:
        bpb=loss.item()*1024/(math.log(2)*2129)
        print(step,hits,bpb,flush=True)
        history.append(dict(step=step,hits=hits,bpb=bpb))
    if hits==1024:
        model.eval();model.set_fast_scoring(True)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,cache_enabled=False):
            generated=torch.full_like(target,meta['bos_id'])
            tokens=[]
            for i in range(1024):
                token=model(generated)[0,i].argmax().item();tokens.append(token)
                if i<1023:generated[0,i+1]=token
        if b''.join(pieces[t] for t in tokens)==text:
            print('Exact greedy generation verified',flush=True)
            break
        model.set_fast_scoring(False);model.train()
    scaler.scale(loss).backward();scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    scaler.step(opt);scaler.update()
else:
    raise RuntimeError('Exact recall not reached')
(out/'transformer-memorize.json').write_text(json.dumps(dict(history=history,parameters=sum(p.numel() for p in model.parameters()),exact_bytes=len(text),exact_tokens=len(tokens)),indent=2))
