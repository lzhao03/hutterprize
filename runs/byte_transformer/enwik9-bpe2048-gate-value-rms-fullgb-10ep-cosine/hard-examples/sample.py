import bisect,json,math,mmap,re
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.kernels.turing.inkling_bookend_moe import bench

out=Path(__file__).resolve().parent
ckpt=out.parent/'epoch-10/latest.pt'
s=torch.load(ckpt,map_location="cpu",weights_only=True)
r=s['result']
assert r['epoch']==10 and r['global_updates']==120360
dataset=Path(r['dataset'])
m=json.loads(dataset.read_text())
ids=np.memmap(dataset.parent/'train.u16',mode='r',dtype='<u2')
width=1024
rows=ids[:len(ids)//width*width].reshape(-1,width)
sel=np.sort(np.random.default_rng(42).choice(len(rows),4096,replace=False))
lengths=np.array(m['token_byte_lengths'],dtype=np.uint16)
offsets=[0]
for i in range(0,len(rows),1024):
    offsets.extend((offsets[-1]+lengths[rows[i:i+1024]].sum(1,dtype=np.int64).cumsum()).tolist())
assert offsets[-1]+int(lengths[ids[len(rows)*width:]].sum())==10**9
torch.backends.cuda.matmul.allow_fp16_accumulation=False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
arm=bench.BenchmarkArm('moe',{'config':s['config']},'cutlass_gelu',fused_anvil=True,compile_loss=False,compile_spectral=False,total_steps=r['global_updates'],loss_reduction='sum',turing_depth_reads=True)
arm.model.load_state_dict(s['model'],strict=True)
arm.model.eval();arm.model.set_fast_scoring(True)
del s
bits=[]
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,cache_enabled=False):
    for batch in np.array_split(sel,len(sel)//16):
        y=torch.from_numpy(rows[batch].astype('int64')).cuda()
        x=torch.full_like(y,m['bos_id']);x[:,1:]=y[:,:-1]
        b=F.cross_entropy(arm.model(x).float().flatten(0,1),y.flatten(),reduction='none').reshape(-1,width).cpu().numpy()/math.log(2)
        bits.extend(b)
bits=np.stack(bits)
byte_counts=lengths[rows[sel]]
bpbs=bits.sum(1,dtype=np.float64)/byte_counts.sum(1)
order=np.argsort(-bpbs)
raw_path=out.parents[2].parent/m['source']
with raw_path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as raw:
    pages=list(re.finditer(rb'(?m)^[ \t]*<page>\s*<title>([^<]*)</title>',raw))
    starts=[x.start() for x in pages]
    examples=[]
    for rank,j in enumerate(order[:410],1):
        row=int(sel[j]); start=offsets[row]
        seg=int(np.argmax(bits[j].reshape(8,128).sum(1)/byte_counts[j].reshape(8,128).sum(1)))
        hot=start+int(byte_counts[j,:seg*128].sum())
        match=pages[bisect.bisect_right(starts,hot)-1]
        examples.append(dict(rank=rank,title=match[1].decode(),bpb=float(bpbs[j]),start=start,hot_offset=hot,
                             excerpt=raw[hot:hot+220].decode(errors='replace')))
summary=dict(checkpoint=str(ckpt),sample_windows=len(sel),seed=42,p90=float(np.quantile(bpbs,.9)),sample_bpb=float(bits.sum(dtype=np.float64)/byte_counts.sum()),examples=examples)
(out/'examples.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(summary['sample_bpb'],summary['p90'])
