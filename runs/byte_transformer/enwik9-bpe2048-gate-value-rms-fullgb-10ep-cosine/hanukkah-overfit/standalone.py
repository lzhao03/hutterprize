from collections import Counter,defaultdict
from pathlib import Path
import json,brotli,zlib,math
import numpy as np
from codec import Decoder,cdf,encode

out=Path(__file__).resolve().parent
with (out.parents[3]/'data/enwik9').open('rb') as f:f.seek(45547145);raw=f.read(2129)
def uvar(n):
    b=bytearray()
    while n>=128:b.append((n&127)|128);n>>=7
    b.append(n);return b
def read(it):
    n=shift=0
    while True:
        v=next(it); n|=(v&127)<<shift
        if v<128:return n
        shift+=7
def serialize(table):
    out=bytearray()
    for k,c in sorted(table.items()):
        out+=uvar(len(k))+k+uvar(len(c))
        for a,t in sorted(c.items()):out.append(a);out+=uvar(t)
    return brotli.compress(bytes(out))
def parse(blob):
    it=iter(brotli.decompress(blob));table={}
    for size in it:
        k=bytes(next(it) for _ in range(size))
        n=read(it);c={}
        for _ in range(n):
            a=next(it);c[a]=read(it)
        table[k]=c
    return table
def ctx(prefix,i):
    return prefix[-i:] if i else b''
def prob(prefix,order,tab):
    p=np.full(256,1/256)
    for i in range(min(order,len(prefix))+1):
        c=tab.get(ctx(prefix,i))
        if c:
            p*=max(0.1,len(c)*.5)
            for a,n in c.items():p[a]+=n
            p/=p.sum()
    return cdf(p)
def adaptive_add(tab,prefix,t,order):
    for i in range(min(order,len(prefix))+1):
        k=ctx(prefix,i);c=tab.setdefault(k,Counter());c[t]+=1
def compress(order,adaptive):
    table={}
    if not adaptive:
        for i,t in enumerate(raw):adaptive_add(table,raw[:i],t,order)
    model=b'' if adaptive else serialize(table)
    ints=[];bits=0
    for i,t in enumerate(raw):
        prefix=raw[:i];c=prob(prefix,order,table);freq=int(c[t+1]-c[t]);ints.append((int(c[t]),freq))
        bits+=20-math.log2(freq)
        if adaptive:adaptive_add(table,prefix,t,order)
    frame=bytes([order+(8 if adaptive else 0)])+len(raw).to_bytes(2,'little')+uvar(len(model))+model+encode(ints)
    return frame,len(model),bits/8
def decode(frame):
    mode=frame[0];order=mode%8;adaptive=mode>=8
    n=int.from_bytes(frame[1:3],'little');it=iter(frame[3:]);s=read(it)
    model=bytes(next(it) for _ in range(s));tab={} if adaptive else parse(model)
    dec=Decoder(bytes(it));raw=bytearray()
    for _ in range(n):
        prefix=bytes(raw);t=dec.next(prob(prefix,order,tab))
        if adaptive:adaptive_add(tab,prefix,t,order)
        raw.append(t)
    dec.finish();return bytes(raw)
results=[]
for adaptive in (False,True):
    for order in (0,1,2,3,5):
        frame,ms,bits=compress(order,adaptive)
        assert decode(frame)==raw
        results.append(dict(method='adaptive' if adaptive else 'trained',order=order,total=len(frame),model=ms,ideal_payload=bits))
b=brotli.compress(raw,quality=11,mode=brotli.MODE_TEXT)
assert brotli.decompress(b)==raw
results.append(dict(method='Brotli',total=len(b)))
(out/'standalone.json').write_text(json.dumps(results,indent=2));print(results)
