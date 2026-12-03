import unittest
import torch
from .model import ByteTransformer, apply_rope

class TestRoPE(unittest.TestCase):
 def test_analytic_pairs(self):
  x=torch.zeros(1,1,2,4); x[0,0,0]=torch.tensor([1.,0.,1.,0.]); x[0,0,1]=torch.tensor([1.,0.,1.,0.])
  c=torch.tensor([[1.,1.],[0.,0.]]); s=torch.tensor([[0.,0.],[1.,.5**.5/2**.5]])
  # Use exact generated basis instead: position1 angles [1,.5].
  phase=torch.outer(torch.arange(2.),10000.**(-torch.arange(0,4,2.)/4)); y=apply_rope(x,phase.cos(),phase.sin())
  self.assertAlmostEqual(float(y[0,0,0,0]),1.0); self.assertAlmostEqual(float(y[0,0,0,1]),0.0,places=6)
  self.assertAlmostEqual(float(y[0,0,1,0]),float(torch.cos(torch.tensor(1.))),places=6)
  self.assertAlmostEqual(float(y[0,0,1,1]),float(torch.sin(torch.tensor(1.))),places=6)
  self.assertAlmostEqual(float(y[0,0,1,2]),float(torch.cos(torch.tensor(.01))),places=6)
  self.assertAlmostEqual(float(y[0,0,1,3]),float(torch.sin(torch.tensor(.01))),places=6)
 def test_norm_and_shift_invariance(self):
  torch.manual_seed(1); q=torch.randn(1,1,8,4); k=torch.randn(1,1,8,4)
  ph=torch.outer(torch.arange(8.),10000.**(-torch.arange(0,4,2.)/4)); c=ph.cos(); s=ph.sin()
  qr=apply_rope(q,c,s); kr=apply_rope(k,c,s)
  torch.testing.assert_close(qr.square().sum(-1),q.square().sum(-1),rtol=1e-5,atol=1e-6)
  shift=3
  for d in (0,1,4):
   vals=[]
   for shift in (0,3):
    a=apply_rope(q[:,:,:1],c[shift+d:shift+d+1],s[shift+d:shift+d+1])
    b=apply_rope(k[:,:,:1],c[shift:shift+1],s[shift:shift+1])
    vals.append((a*b).sum())
   torch.testing.assert_close(vals[0],vals[1],rtol=1e-5,atol=1e-6)
 def test_model_properties(self):
  torch.manual_seed(42); plain=ByteTransformer(context=16,width=16,heads=4,layers=2)
  torch.manual_seed(42); rope=ByteTransformer(context=16,width=16,heads=4,layers=2,position_encoding='rope')
  st=rope.state_dict(); self.assertFalse(any('pos.' in k or 'rope_' in k for k in st))
  for k,v in plain.state_dict().items():
   if not k.startswith('pos.'): self.assertTrue(torch.equal(v,st[k]),k)
  self.assertIsNone(rope.pos)
  x=torch.tensor([[0,1,2,3,4,5,6,7]]); x2=x.clone(); x2[:,5:]=250
  rope.eval()
  with torch.no_grad(): a=rope(x); b=rope(x2)
  torch.testing.assert_close(a[:,:5],b[:,:5],rtol=1e-5,atol=1e-5)
  loss=rope(x).square().mean(); loss.backward()
  self.assertTrue(all(torch.isfinite(p.grad).all() for p in rope.parameters() if p.grad is not None))
  full=ByteTransformer(context=1024,width=256,heads=4,layers=6,position_encoding='rope')
  self.assertEqual(sum(p.numel() for p in full.parameters()),4804608)
if __name__=='__main__': unittest.main()
