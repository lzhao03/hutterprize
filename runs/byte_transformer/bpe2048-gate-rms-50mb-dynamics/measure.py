import json, math
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from experiments.byte_transformer import fused_anvil_pilot as anvil
from src.kernels.turing.inkling_bookend_moe import turing_depth_read as depth

ROOT=Path(__file__).resolve().parent
LN2=math.log(2)

def write(path,record):
    with path.open('a') as f:
        f.write(json.dumps(record,allow_nan=False)+'\n')

def rms(x):
    return x.float().square().mean().sqrt()

def dist(x):
    v=x.detach().float().flatten()
    v=v[::max(1,v.numel()//65536)]
    return torch.quantile(v,torch.tensor([.01,.5,.99,.999],device=v.device)).tolist()+[v.max().item()]

class Monitor:
    def __init__(self,arm,output,order,metadata,total):
        self.arm,self.out,self.total=arm,output,total
        lens=np.asarray(metadata['token_byte_lengths'],dtype=np.int32)
        ids=np.fromfile(output.parent/'data/train.u16',dtype='<u2')
        raw=np.add.reduceat(lens[ids],np.arange(0,len(ids),1024),dtype=np.int64)
        self.bytecounts=np.r_[raw,0][order].sum(1)
        self.recent=deque(maxlen=20)
        self.sample={0,1,2,5,10,20,35,50,75,total,*range(100,total,50)}
        probe=np.fromfile(ROOT/'probe/data/train.u16',dtype='<u2')
        rows=np.random.default_rng(511).choice(len(probe)//1024,64,replace=False)
        y=probe[:len(probe)//1024*1024].reshape(-1,1024)[rows]
        self.y=torch.tensor(y.astype('int64'),device='cuda')
        self.x=torch.zeros_like(self.y); self.x[:,1:]=self.y[:,:-1]
        self.bytes=lens[y]
        tok=json.loads((ROOT.parent/'enwik9-raw-bpe2048-full-corpus-20261210a/tokenizer.json').read_text())
        pieces={i:t.lstrip('Ġ') for t,i in tok['model']['vocab'].items()}
        self.groups={name:np.isin(y,[i for i,t in pieces.items() if pred(i,t)]) for name,pred in {
            'digits':lambda i,t:t.isascii() and t.isdigit(), 'word_start':lambda i,t:tok['model']['vocab'].get('Ġ'+t)==i and t.isalpha(),
            'punctuation':lambda i,t:t and t.isascii() and all(c in __import__('string').punctuation for c in t)}.items()}
        freq=np.bincount(ids,minlength=len(lens))
        rank=np.argsort(np.argsort(-freq,kind='stable'),kind='stable')[y]
        for a,b in [(0,32),(32,128),(128,512),(512,2048)]:
            self.groups[f'frequency_{a+1}_{b}']=(rank>=a)&(rank<b)
        self.last_routes={}; self.last_windows=None
        self.names={id(p):n for n,p in arm.model.named_parameters()}
        self.original=anvil._apply_batch
        anvil._apply_batch=self.apply
        self.active=False

    @torch.no_grad()
    def apply(self,batch,direction,shrink,lr):
        if not self.active:
            return self.original(batch,direction,shrink,lr)
        params=batch[0]
        old=[p.clone() for p in params]
        self.original(batch,direction,shrink,lr)
        for p,w,u in zip(params,old,direction,strict=True):
            delta=p-w; g=p.grad; mask=w*u>0
            base=rms(w).item()
            self.tensors[self.names[id(p)]]=dict(weight_rms=base,grad_rms_before_clip=rms(g).item()/self.clip,
                update_rms=rms(delta).item(),relative_update=rms(delta).item()/base if base else None,
                decay_fraction=mask.float().mean().item(),decay_rms=rms(w*mask).item()*shrink,
                direction_grad_cosine=F.cosine_similarity(u.float().flatten(),g.float().flatten(),dim=0).item())

    def before(self,step,norm):
        self.active=step in self.sample
        self.norm=norm.item()
        self.clip=min(1.,1/(self.norm+1e-6))
        self.tensors={}

    def after(self,step,nats):
        self.active=False
        self.recent.append((nats/LN2,int(self.bytecounts[step-1])))
        write(self.out/'steps.jsonl',dict(step=step,global_step=self.arm.group['step'],lr=self.arm.group['lr'],
             recent20_bpb=sum(x for x,_ in self.recent)/sum(y for _,y in self.recent),bits=nats/LN2,
             raw_bytes=int(self.bytecounts[step-1]),grad_norm=self.norm,clip=self.clip,amp_scale=self.arm.scaler.get_scale(),retries=self.arm.retries))
        if step in self.sample:
            write(self.out/'tensors.jsonl',dict(step=step,tensors=self.tensors))
            self.probe(step)

    @torch.inference_mode()
    def probe(self,step):
        m=self.arm.model
        m.eval();m.set_fast_scoring(True)
        records=[]; routes={}; current={}
        def project(block,attention,q):
            a=attention.transpose(1,2).reshape_as(q)
            gate=block.attention_output_gate(q).float().sigmoid()
            current.update(gate_quantiles=dist(gate),gate_low=(gate<.05).float().mean().item(),gate_high=(gate>.95).float().mean().item(),
                           attention_rms=rms(a).item(),gated_attention_rms=rms(a*gate).item())
            return block.out((a.float()*gate).to(a.dtype))
        def ff_hook(layer,ff,args,out):
            x=args[0].reshape(-1,256).half()
            ex,_=ff.route(x); route=ex.flatten().cpu().numpy()
            visit=len(records);key=str(visit)
            current.update(layer=layer,visit=visit,expert_fraction=(np.bincount(route,minlength=4)/route.size).tolist(),
                           expert_output_abs=dist(out.abs()))
            prev=self.last_routes.get(key)
            if prev is not None: current['route_change_since_probe']=float((route!=prev).mean())
            for prev_i in reversed(range(visit)):
                if records[prev_i]['layer']==layer:
                    current['route_change_between_visits']=float((route!=routes[str(prev_i)]).mean());break
            routes[key]=route
            projections=[]
            for e in range(4):
                hit=x[ex.flatten()==e][::16]
                if len(hit): projections.append(F.linear(hit,ff.up[e].half(),ff.up_bias.half()))
            g,u=torch.cat(projections).float().chunk(2,dim=-1)
            current.update(swiglu_gate_abs=dist(g.abs()),swiglu_up_abs=dist(u.abs()),gate_near_cap=(g.abs()>4*1.4722).float().mean().item(),
                           up_near_cap=(u.abs()>25*1.4722).float().mean().item())
            records.append(current.copy());current.clear()
        orig_rms=F.rms_norm
        def observe_rms(x,shape,*args,**kwargs):
            if x.ndim==4 and x.shape[-1]==64: current['value_head_rms_quantiles']=dist(x.float().square().mean(-1).sqrt())
            return orig_rms(x,shape,*args,**kwargs)
        def depth_wrapper(fn):
            def wrapped(*args):
                result=fn(*args)
                probs=result[1]
                current.setdefault('depth_weights',[]).append(probs.float().mean(-1).tolist())
                return result
            return wrapped
        orig_mix=depth.fused_loop_message_gate
        def mix(g,c,msg,*args):
            shape=(c.size(-1),)
            z=torch.cat((orig_rms(c.float(),shape,eps=1e-6),orig_rms(msg.float(),shape,eps=1e-6)),dim=-1)
            h=g.down(z.to(g.down.weight.dtype))
            with torch.autocast('cuda',enabled=False):
                forget,receive=F.linear(h.float(),g.out.weight.float()).tanh().chunk(2,dim=-1)
            current.setdefault('loop_gates',[]).append(dict(forget=dist(forget),receive=dist(receive),message_to_current=(rms(receive*msg)/rms(c)).item()))
            return orig_mix(g,c,msg,*args)
        def losses(x,y):
            return F.cross_entropy(m(x).float().flatten(0,1),y.flatten(),reduction='none').reshape_as(y).cpu().numpy()/LN2
        try:
            with torch.autocast('cuda',dtype=torch.float16,cache_enabled=False):
                with ExitStack() as hooks:
                    for i,b in enumerate(m.blocks):
                        hooks.enter_context(patch.object(b,'_project_attention_output',lambda a,q,b=b:project(b,a,q)))
                        hooks.callback(b.ff.register_forward_hook(lambda mod,args,out,i=i:ff_hook(i,mod,args,out)).remove)
                    hooks.enter_context(patch.object(F,'rms_norm',observe_rms))
                    for name in ('_norm_forward','_forward'):
                        hooks.enter_context(patch.object(depth,name,depth_wrapper(getattr(depth,name))))
                    hooks.enter_context(patch.object(depth,'fused_loop_message_gate',mix))
                    measured=losses(self.x[:16],self.y[:16])
                regular=np.concatenate([losses(x,y) for x,y in zip(self.x.split(16),self.y.split(16))])
                np.testing.assert_allclose(measured,regular[:16],atol=.005,rtol=.001)
                with ExitStack() as hooks:
                    for b in m.blocks:
                        hooks.enter_context(patch.object(b,'_project_attention_output',lambda a,q,b=b:b.out(a.transpose(1,2).reshape_as(q))))
                    bypass=np.concatenate([losses(x,y) for x,y in zip(self.x.split(16),self.y.split(16))])
            self.last_routes=routes
            windows=regular.sum(1,dtype=np.float64)/self.bytes.sum(1)
            bucket_path=ROOT/'difficulty.npy'
            if not bucket_path.exists(): np.save(bucket_path,np.argsort(windows))
            groups=np.array_split(np.load(bucket_path),5)
            write(self.out/'probes.jsonl',dict(step=step,bpb=float(regular.sum(dtype=np.float64)/self.bytes.sum()),
                 bypass_bpb=float(bypass.sum(dtype=np.float64)/self.bytes.sum()),window_bpb=windows.tolist(),
                 window_delta=None if self.last_windows is None else (windows-self.last_windows).tolist(),
                 quintile_bpb=[float(regular[g].sum(dtype=np.float64)/self.bytes[g].sum()) for g in groups],
                 group_bpt={k:float(regular[v].mean()) for k,v in self.groups.items() if v.any()},visits=records,final_read=current))
            self.last_windows=windows
        finally:
            m.set_fast_scoring(False);m.train()
