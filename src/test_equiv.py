# Sanity check: if one block covers the whole sequence, sparse == full.
import torch
from models import FullAttention, SparseAttention
torch.manual_seed(0)
B,G,L,d,h=2,7,40,32,4
x=torch.randn(B,G+L,d); m=torch.ones(B,G+L,dtype=torch.bool)
f=FullAttention(d,h); s=SparseAttention(d,h,block=64); s.load_state_dict(f.state_dict())
print("max diff (b>=L):", (f(x,G,m)-s(x,G,m)).abs().max().item())
# band check: with b=8, sequence token 0 must not see token 30
s2=SparseAttention(d,h,block=8); s2.load_state_dict(f.state_dict())
x2=x.clone(); x2[:,G+30]+=10
print("token0 unchanged by far token:", torch.allclose(s2(x,G,m)[:,G], s2(x2,G,m)[:,G], atol=1e-6))
print("global token sees far token:", not torch.allclose(s2(x,G,m)[:,0], s2(x2,G,m)[:,0]))
