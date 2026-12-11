import copy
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
    opt.step()
    if step%200==0:
        packet=frame(pack(m))
        if best is None or len(packet)<len(best):
            best=packet
            start_step=step
            saved_model=copy.deepcopy(m.state_dict())
            saved_optimizer=copy.deepcopy(opt.state_dict())
assert best==(ROOT/'preset-4.bin').read_bytes()

m.load_state_dict(saved_model)
opt.load_state_dict(saved_optimizer)
records=[]
best_step=0
for step in range(1,1001):
    lr=.008*(1+math.cos(math.pi*(step-1)/999))/2
    opt.param_groups[0]['lr']=lr
    opt.zero_grad()
    objective(qat_params(m)).backward()
    opt.step()
    if step%10==0 or step==1:
        packet=frame(pack(m))
        records.append(dict(step=step,lr=lr,total_bytes=len(packet)))
        if len(packet)<len(best):
            best=packet
            best_step=step
assert decode(best)==raw and decode(packet)==raw
(ROOT/'cosine1000-best.bin').write_bytes(best)
(ROOT/'cosine1000-final.bin').write_bytes(packet)
report=dict(original_checkpoint_step=start_step,additional_steps=1000,best_observed_step=best_step,best_bytes=len(best),final_bytes=len(packet),trace=records)
(ROOT/'cosine1000.json').write_text(json.dumps(report,indent=2))
print({k:v for k,v in report.items() if k!='trace'})
