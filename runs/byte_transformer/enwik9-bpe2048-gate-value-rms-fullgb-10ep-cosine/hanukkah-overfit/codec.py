import bisect
import numpy as np

# Byte-renormalized rANS with a positive-frequency 20-bit CDF.
SCALE=1<<20
LOW=1<<23

def cdf(probs):
    f=np.floor(np.cumsum(probs/probs.sum())*(SCALE-len(probs))+.5).astype(np.int64)+np.arange(1,len(probs)+1)
    return np.r_[0,f]

def encode(intervals):
    state=LOW
    buf=bytearray()
    for start,freq in reversed(intervals):
        while state>=((LOW//SCALE)<<8)*freq:
            buf.append(state&255)
            state>>=8
        state=(state//freq)*SCALE+state%freq+start
    return state.to_bytes(4,'little')+buf[::-1]

class Decoder:
    def __init__(self,blob):
        self.state=int.from_bytes(blob[:4],'little')
        self.buf=iter(blob[4:])
    def next(self,c):
        u=self.state%SCALE
        sym=bisect.bisect_right(c,u)-1
        start,freq=int(c[sym]),int(c[sym+1]-c[sym])
        self.state=freq*(self.state//SCALE)+u-start
        while self.state<LOW:self.state=self.state*256+next(self.buf)
        return sym
    def finish(self):
        assert self.state==LOW and next(self.buf,None) is None
