"""Single-window masked diffusion codec. Run with the CPU PyTorch environment."""
from pathlib import Path
import json, struct, sys, math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from codec import cdf,encode,Decoder

ROOT=Path(__file__).resolve().parent
# Fixed decoder presets: hidden width, number of learned position buckets.
PRESETS=[(2,8),(6,32),(16,128),(32,512),(3,17)]
LEVELS=10
torch.set_num_threads(1)
torch.manual_seed(827)

def schedule(n,seed):
    perm=np.random.default_rng(seed).permutation(n)
    groups=np.array_split(perm,LEVELS)
    return [np.sort(g) for g in groups]

def context(state,idx,mask):
    visible=np.flatnonzero(state!=mask)
    padded=np.r_[-2,-1,visible,len(state),len(state)+1]
    a=np.searchsorted(padded,idx)
    loc=padded[a[:,None]+np.array([-1,0,-2,1])]
    return torch.tensor(np.where((loc>=0)&(loc<len(state)),state[np.clip(loc,0,len(state)-1)],mask),dtype=torch.long)

def examples(y,k,seed):
    state=np.full(len(y),k)
    records=[]
    for t,g in enumerate(schedule(len(y),seed)):
        records.append((context(state,g,k),torch.tensor(g),torch.full((len(g),),t),torch.tensor(y[g])))
        state[g]=y[g]
    return tuple(torch.cat(v) for v in zip(*records))

class Model(nn.Module):
    def __init__(self,k,preset):
        super().__init__()
        w,p=PRESETS[preset]
        def param(*dims):
            return nn.Parameter(torch.randn(dims)*.17)
        self.emb=param(k+1,w)
        self.bias=param(k)
        self.transform=param(4,w,w)
        self.time=param(LEVELS,w)
        self.pos=param(p,w)
        self.block=param(16,w)

    def forward(self,ctx,pos,t,params):
        emb,bias,transform,time,place,block=params
        p=place.size(0)
        h=place[pos%p]+block[(pos//p)%16]+time[t]
        h=h+torch.einsum('bkd,kdh->bh',emb[ctx],transform)
        return torch.tanh(h)@emb[:-1].T+bias

def quant(p):
    scale=p.detach().abs().max().clamp_min(1e-6)/7
    q=(p/scale).round().clamp(-7,7)
    return q,scale

def qat_params(m):
    return [p+(q*s-p).detach() for p in m.parameters() for q,s in [quant(p)]]

def pack(m):
    buf=bytearray()
    for p in m.parameters():
        q,s=quant(p)
        a=(q.detach().numpy().ravel()+7).astype('uint8')
        if len(a)%2:a=np.r_[a,np.uint8(0)]
        buf+=struct.pack('<f',s.item())+(a[::2]+16*a[1::2]).tobytes()
    return bytes(buf)

def unpack(blob,m):
    off=0;params=[]
    for p in m.parameters():
        s=struct.unpack_from('<f',blob,off)[0];off+=4
        n=p.numel();size=(n+1)//2
        v=np.frombuffer(blob[off:off+size],np.uint8);off+=size
        a=np.column_stack([v%16,v//16]).ravel()[:n].astype('float32')
        params.append(torch.tensor((a-7)*s).reshape(p.shape))
    return params,off

def codec(m,params,n,k,y=None,blob=None):
    state=np.full(n,k)
    ints=[]
    decoder=Decoder(blob) if y is None else None
    with torch.no_grad():
        for t,g in enumerate(schedule(n,0)):
            logits=m(context(state,g,k),torch.tensor(g),torch.full((len(g),),t),params)
            probs=torch.softmax(logits.double(),dim=1).numpy()
            for i,p in zip(g,probs):
                c=cdf(p)
                if decoder:state[i]=decoder.next(c)
                else:
                    a=y[i];state[i]=a;ints.append((int(c[a]),int(c[a+1]-c[a])))
    if decoder:
        decoder.finish()
        return state
    return encode(ints)

def decode(frame):
    preset,n,k=struct.unpack_from('<BHB',frame)
    alphabet=np.frombuffer(frame[4:4+k],np.uint8)
    m=Model(k,preset)
    params,size=unpack(frame[4+k:],m)
    seq=codec(m,params,n,k,blob=frame[4+k+size:])
    return alphabet[seq].tobytes()

def main():
    with (ROOT.parents[4]/'data/enwik9').open('rb') as f:f.seek(45547145);raw=f.read(2129)
    alphabet,y=np.unique(np.frombuffer(raw,np.uint8),return_inverse=True)
    y=y.astype('int64');k=len(alphabet)
    fixed=examples(y,k,0)
    random=tuple(torch.cat(col) for col in zip(*(examples(y,k,i) for i in range(1,17))))
    summary=[]
    for preset in [4]:
        torch.manual_seed(827)
        m=Model(k,preset); opt=torch.optim.Adam(m.parameters(),lr=.025)
        best=None
        trace=[]
        for step in range(1,2401):
            # Mix alternate corruption paths with the public coding path.
            # Late fitting concentrates on actual coding probabilities.
            data=random if step<1000 and step%3==0 else fixed
            idx=torch.randint(len(data[0]),(384,))
            ctx,pos,t,labels=[v[idx] for v in data]
            opt.param_groups[0]['lr']=.025*(1+math.cos(math.pi*(step-1)/2399))/2
            logits=m(ctx,pos,t,qat_params(m) if step>400 else list(m.parameters()))
            loss=F.cross_entropy(logits,labels);opt.zero_grad();loss.backward();opt.step()
            if step%200==0 or step==1:
                model=pack(m);params,_=unpack(model,m);pay=codec(m,params,len(y),k,y=y)
                frame=struct.pack('<BHB',preset,len(y),k)+alphabet.tobytes()+model+pay
                trace.append(dict(step=step,lr=opt.param_groups[0]["lr"],bytes=len(frame)))
                if best is None or len(frame)<len(best[0]):best=frame,len(model),len(pay)
        assert decode(frame)==raw
        (ROOT/"cosine2400-final.bin").write_bytes(frame)
        final_bytes=len(frame)
        frame,size,payload=best
        dest=ROOT/'cosine2400-best.bin';dest.write_bytes(frame)
        assert decode(dest.read_bytes())==raw
        summary.append(dict(final_bytes=final_bytes,trace=trace,width=PRESETS[preset][0],parameters=sum(p.numel() for p in m.parameters()),weights_and_scales=size,alphabet_and_header=4+k,payload=payload,total=len(frame)))
        print(summary[-1],flush=True)
        (ROOT/'cosine2400.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
