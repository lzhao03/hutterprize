import json
import numpy as np
from scipy.optimize import minimize
from codec import cdf,encode,Decoder

def soft(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def experts(prefix,vocab):
    # Unigram, previous-token bigram, and longest previous matching suffix.
    n=len(prefix); u=np.zeros(vocab); b=u.copy(); h=u.copy()
    if n:
        u=np.bincount(prefix,minlength=vocab).astype(float)
        longest=0
        for i in range(1,n):
            if prefix[i-1]!=prefix[-1]:continue
            b[prefix[i]]+=1
            k=1
            while k<i and prefix[i-k-1]==prefix[-k-1]:k+=1
            if k>longest:
                longest=k;h.fill(0)
            if k==longest:h[prefix[i]]+=1
    return u,b,h

def columns(l,prefix):
    p=soft(l)
    u,b,h=experts(prefix,len(l))
    # Geometric boosts preserve the transformer's resolution among candidates.
    return np.column_stack([np.log1p(u),np.log1p(b),np.log1p(h)])

def experiment(out,L,y,pieces,empty,prediction):
    cols=np.stack([columns(l,y[:i]) for i,l in enumerate(L)])
    def fit(indices,ii):
        X=cols[ii][:,:,indices];ll=L[ii];yy=y[ii]
        def fun(w):
            z=ll+(X*w).sum(2);p=soft(z)
            loss=-np.log(p[np.arange(len(yy)),yy]).sum()
            p[np.arange(len(yy)),yy]-=1
            return loss,np.einsum('ij,ijk->k',p,X)
        opt=minimize(fun,np.zeros(len(indices)),jac=True,bounds=[(-4,4)]*len(indices),method='L-BFGS-B')
        return np.rint(opt.x*24).astype('i1')
    candidates=[];modes=[(0,),(1,),(2,),(0,1,2)]
    for mode,indices in enumerate(modes):
        for blocks in (1,2,4,8):
            param=[];ints=[]
            for ii in np.array_split(np.arange(len(y)),blocks):
                w=fit(list(indices),ii)
                param.extend(w)
                for i in ii:
                    prob=soft(L[i]+cols[i][:,indices]@(w.astype(float)/24))
                    c=cdf(prob);t=y[i];ints.append((int(c[t]),int(c[t+1]-c[t])))
            # 1 mode byte (also encodes number of blocks) + 2 byte token count.
            frame=bytes([mode+4*(blocks.bit_length()-1)])+len(y).to_bytes(2,'little')+np.array(param,dtype='i1').tobytes()+encode(ints)
            candidates.append((len(frame),frame))
    size,frame=min(candidates)
    (out/'copy.rans').write_bytes(frame)
    frame=(out/'copy.rans').read_bytes()
    mode=frame[0]%4;blocks=1<<(frame[0]//4);indices=modes[mode]
    n=int.from_bytes(frame[1:3],'little');m=len(indices)*blocks
    weights=np.frombuffer(frame[3:3+m],dtype='i1').reshape(blocks,-1)/24
    dec=Decoder(frame[3+m:]);seq=[];x=empty()
    for i in range(n):
        l=prediction(x,i);c=cdf(soft(l+columns(l,seq)[:,indices]@weights[i*blocks//n]))
        seq.append(dec.next(c))
        if i+1<n:x[0,i+1]=seq[-1]
    dec.finish()
    assert seq==list(y)
    stats=dict(bytes=size,weights=weights.tolist(),indices=indices,blocks=blocks,header_bytes=3+m)
    (out/'copy.json').write_text(json.dumps(stats,indent=2))
    print(stats)
