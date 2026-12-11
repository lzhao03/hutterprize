from test_400 import *
# Load the same model definition without executing its training loop.
import ast
source=(ROOT/'fourier_fp32.py').read_text()
cls=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef) and x.name=='FourierModel')
exec(compile(ast.Module(body=[cls],type_ignores=[]),'fourier_fp32.py','exec'))
with (ROOT.parents[4]/'data/enwik9').open('rb') as f:f.seek(45547145);raw=f.read(2129)
alpha,y=np.unique(np.frombuffer(raw,np.uint8),return_inverse=True)
fixed=examples(y,len(alpha),0)
model=FourierModel(len(alpha),4,len(y))
model.load_state_dict(torch.load(ROOT/'fourier-fp32.pt',weights_only=True))
model=model.double()
shapes=[p.shape for p in model.parameters()]
sizes=[p.numel() for p in model.parameters()]
w=torch.cat([p.detach().flatten() for p in model.parameters()]).requires_grad_()
def loss(w):
    params=[p.reshape(shape) for p,shape in zip(w.split(sizes),shapes)]
    return F.cross_entropy(model(*fixed[:3],params),fixed[3])
l=loss(w)
g,=torch.autograd.grad(l,w,create_graph=True)
H=torch.stack([torch.autograd.grad(v,w,retain_graph=True)[0] for v in g])
eig,vec=torch.linalg.eigh((H+H.T)/2)
with torch.no_grad():
    print('loss gradl2 gradrms min and max eig',l.item(),g.norm().item(),g.square().mean().sqrt().item(),eig[0].item(),eig[-1].item())
    for label,d in [('negative gradient',-g/g.norm()),('min eigenvector',vec[:,0])]:
        scores=[(loss(w+a*d).item(),a) for a in [-1,-.3,-.1,-.03,-.01,-.003,.003,.01,.03,.1,.3,1]]
        print(label,min(scores))
