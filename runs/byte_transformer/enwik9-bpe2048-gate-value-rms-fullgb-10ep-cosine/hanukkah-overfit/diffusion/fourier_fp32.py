from test_400 import *
import copy

with (ROOT.parents[4]/'data/enwik9').open('rb') as f:
    f.seek(45547145);raw=f.read(2129)
alphabet,y=np.unique(np.frombuffer(raw,np.uint8),return_inverse=True)
y=y.astype('int64'); k=len(alphabet);fixed=examples(y,k,0)
class FourierModel(Model):
    def __init__(self,k,preset,length):
        super().__init__(k,preset)
        angle=torch.arange(length,dtype=torch.float64)*(2*math.pi)
        features=torch.stack([(angle/length).sin(),(angle/length).cos(),(angle/16).sin()],dim=1).float()
        assert features.unique(dim=0).shape[0]==length
        self.register_buffer("fourier",features,persistent=False)

    def forward(self,ctx,pos,t,params):
        emb,bias,transform,time,place,block=params
        p=place.size(0)
        h=place[pos%p]+block[(pos//p)%16]+time[t]+self.fourier[pos]
        h=h+torch.einsum('bkd,kdh->bh',emb[ctx],transform)
        return torch.tanh(h)@emb[:-1].T+bias

baseline=Model(k,4)
baseline.load_state_dict(torch.load(ROOT/'memorize-fp32.pt',weights_only=True))
first=fixed[2]==0
with torch.no_grad():
    target=fixed[3][first]
    base_logits=baseline(*(a[first] for a in fixed[:3]),list(baseline.parameters()))
    print("original first round",int((base_logits.argmax(1)==target).sum()),len(target),flush=True)
torch.manual_seed(827)
m=FourierModel(k,4,len(y));params=list(m.parameters())
def logits(): return m(*fixed[:3],params)
def objective():return F.cross_entropy(logits(),fixed[3])
best=float('inf'); best_state=None;history=[]
def check(stage,step):
    global best,best_state
    with torch.no_grad():
        z=logits();loss=F.cross_entropy(z,fixed[3]).item()
        correct=int((z.argmax(dim=1)==fixed[3]).sum())
    if loss<best:
        best=loss;best_state=copy.deepcopy(m.state_dict())
    history.append(dict(stage=stage,step=step,nats=loss,correct=correct))
    print(stage,step,round(loss,5),correct,flush=True)

opt=torch.optim.Adam(params,lr=.02)
for step in range(1,10001):
    opt.param_groups[0]['lr']=.002+.018*(1+math.cos(math.pi*(step-1)/9999))/2
    opt.zero_grad();objective().backward();opt.step()
    if step in (1,400,2400,5000,10000):check('full_batch_adam',step)
m.load_state_dict(best_state)
opt=torch.optim.LBFGS(params,lr=.8,max_iter=20,line_search_fn='strong_wolfe',tolerance_change=1e-10)
def closure():
    opt.zero_grad();loss=objective();loss.backward();return loss
for block in range(1,101):
    opt.step(closure)
    if block%10==0:check('lbfgs',opt.state[params[0]]['n_iter'])
m.load_state_dict(best_state)
with torch.no_grad():
    z=logits()
    teacher_correct=int((z.argmax(1)==fixed[3]).sum())
    state=np.full(len(y),k)
    for t,g in enumerate(schedule(len(y),0)):
        state[g]=m(context(state,g,k),torch.tensor(g),torch.full((len(g),),t),params).argmax(1).numpy()
    encoded=codec(m,params,len(y),k,y=y)
    assert np.array_equal(codec(m,params,len(y),k,blob=encoded),y)
    payload=len(encoded)
    first_correct=int((z[first].argmax(1)==target).sum())
    print("Fourier first round",first_correct,len(target),flush=True)
    print('best: nats, correct with context, correct from masks, rANS bytes',best,teacher_correct,int((state==y).sum()),payload,flush=True)
torch.save(best_state,ROOT/'fourier-fp32.pt')
(ROOT/'fourier-fp32.json').write_text(json.dumps(dict(parameters=sum(p.numel() for p in params),history=history,
    best_nats=best,teacher_correct=teacher_correct,from_masks_correct=int((state==y).sum()),
    first_correct=first_correct,first_total=len(target),total=len(y),payload_bytes=payload),indent=2))
