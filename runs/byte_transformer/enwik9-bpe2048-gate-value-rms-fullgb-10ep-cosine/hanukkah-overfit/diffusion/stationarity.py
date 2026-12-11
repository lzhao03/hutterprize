from test_400 import *

with (ROOT.parents[4]/'data/enwik9').open('rb') as f:
    f.seek(45547145); raw=f.read(2129)
alphabet,y=np.unique(np.frombuffer(raw,np.uint8),return_inverse=True)
k=len(alphabet)
fixed=examples(y,k,0)
random=tuple(torch.cat(col) for col in zip(*(examples(y,k,i) for i in range(1,17))))
torch.manual_seed(827)
m=Model(k,4)
opt=torch.optim.Adam(m.parameters(),lr=.025)
def objective(params):
    return F.cross_entropy(m(*fixed[:3],params),fixed[3])
def frame(model):
    params,_=unpack(model,m)
    return struct.pack('<BHB',4,len(y),k)+alphabet.tobytes()+model+codec(m,params,len(y),k,y=y)
best=None
gs=[];norms=[];losses=[]
for step in range(1,2401):
    data=random if step<1000 and step%3==0 else fixed
    idx=torch.randint(len(data[0]),(384,))
    ctx,pos,t,lab=[v[idx] for v in data]
    if step==1500:opt.param_groups[0]['lr']=.008
    params=qat_params(m) if step>400 else list(m.parameters())
    loss=F.cross_entropy(m(ctx,pos,t,params),lab)
    opt.zero_grad();loss.backward()
    if step>2300:
        gs.append(torch.cat([p.grad.flatten() for p in m.parameters()]))
        v=objective(qat_params(m));losses.append(v.item())
        norms.append(torch.cat([x.flatten() for x in torch.autograd.grad(v,tuple(m.parameters()))]).norm().item())
    opt.step()
    if step%200==0:
        packet=frame(pack(m))
        if best is None or len(packet)<len(best):best=packet
assert best==(ROOT/'preset-4.bin').read_bytes()
cos=F.cosine_similarity(torch.stack(gs[:-1]),torch.stack(gs[1:]),dim=1)
print('last 100: minibatch cosine median, negative pairs, full STE norm median, full loss min-max',float(cos.median()),int((cos<0).sum()),np.median(norms),min(losses),max(losses))
for g in opt.param_groups:g['lr']=.0008
small_best=None
for step in range(100):
    opt.zero_grad();objective(qat_params(m)).backward();opt.step()
    if (step+1)%10==0:
        packet=frame(pack(m))
        if small_best is None or len(packet)<len(small_best):small_best=packet
print('small full batch steps best bytes',len(small_best))
# Test the actual saved four-bit model in its discrete one-coordinate neighborhood.
header=4+k
model=bytearray(best[header:header+225])
params,_=unpack(model,m)
initial=objective(params).item(); improves=0; largest=0; winner=None; count=0
offset=0
with torch.no_grad():
    for p in params:
        scale=struct.unpack_from('<f',model,offset)[0]; offset+=4
        for i in range(p.numel()):
            j=offset+i//2;shift=4*(i%2)
            code=(model[j]>>shift)&15
            for change in (-1,1):
                if not 0<=code+change<=14:continue
                val=p.flatten()[i].item()
                p.flatten()[i]=(code+change-7)*scale
                improvement=initial-objective(params).item()
                count+=1
                if improvement>1e-7:improves+=1
                if improvement>largest:largest=improvement;winner=(j,shift,code+change)
                p.flatten()[i]=val
        offset+=(p.numel()+1)//2
j,shift,code=winner
model[j]=(model[j]&~(15<<shift))|(code<<shift)
packet=frame(model);assert decode(packet)==raw and decode(small_best)==raw
print('initial loss, improving neighbors/total, best loss improvement, original bytes, new bytes', initial,improves,count,largest,len(best),len(packet))
(ROOT/'preset-4-neighbor.bin').write_bytes(packet)
(ROOT/'preset-4-refined.bin').write_bytes(small_best)
