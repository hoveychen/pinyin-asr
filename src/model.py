import torch,torch.nn as nn,torch.nn.functional as F
def rope(x,pos):                       # x: B,h,T,d
    d=x.shape[-1]; f=1/(10000**(torch.arange(0,d,2,device=x.device).float()/d)); a=pos[:,None]*f; s,c=a.sin().to(x.dtype),a.cos().to(x.dtype)
    u,v=x[...,::2],x[...,1::2]; return torch.stack((u*c-v*s,u*s+v*c),-1).flatten(-2)
class FFN(nn.Module):
    def __init__(s,d,e,p): super().__init__(); s.n=nn.LayerNorm(d); s.a=nn.Linear(d,d*e); s.b=nn.Linear(d*e,d); s.p=nn.Dropout(p)
    def forward(s,x): return s.p(s.b(s.p(F.silu(s.a(s.n(x))))))
class Att(nn.Module):
    def __init__(s,d,h,p): super().__init__(); s.n=nn.LayerNorm(d); s.q=nn.Linear(d,3*d); s.o=nn.Linear(d,d); s.h=h; s.p=p
    def forward(s,x,m):
        B,T,d=x.shape; q,k,v=s.q(s.n(x)).view(B,T,3,s.h,d//s.h).permute(2,0,3,1,4); pos=torch.arange(T,device=x.device).float()
        y=F.scaled_dot_product_attention(rope(q,pos),rope(k,pos),v,attn_mask=m[:,None,None],dropout_p=s.p if s.training else 0)
        return F.dropout(s.o(y.transpose(1,2).reshape(B,T,d)),s.p,s.training)
class Conv(nn.Module):
    def __init__(s,d,k,p): super().__init__(); s.n=nn.LayerNorm(d); s.a=nn.Conv1d(d,2*d,1); s.c=nn.Conv1d(d,d,k,padding=k//2,groups=d); s.bn=nn.BatchNorm1d(d); s.b=nn.Conv1d(d,d,1); s.p=nn.Dropout(p)
    def forward(s,x,m):
        x=s.n(x).transpose(1,2)*m[:,None]; x=F.glu(s.a(x),1); x=s.b(F.silu(s.bn(s.c(x)))); return s.p(x.transpose(1,2))*m[...,None]
class Block(nn.Module):
    def __init__(s,d,h,e,k,p): super().__init__(); s.f1=FFN(d,e,p); s.at=Att(d,h,p); s.cv=Conv(d,k,p); s.f2=FFN(d,e,p); s.n=nn.LayerNorm(d)
    def forward(s,x,m): x=x+.5*s.f1(x); x=x+s.at(x,m); x=x+s.cv(x,m); return s.n(x+.5*s.f2(x))
class Net(nn.Module):
    """log-mel(80) -> 4x 下采样(40ms) -> Conformer -> CTC; 0=blank"""
    def __init__(s,V,d=176,L=8,h=4,e=2,k=15,p=.1,c=64,inter=None):
        super().__init__(); s.c1=nn.Conv2d(1,c,3,2,1); s.dw=nn.Conv2d(c,c,3,2,1,groups=c); s.c2=nn.Conv2d(c,c,1); s.pr=nn.Linear(c*20,d); s.p=nn.Dropout(p)
        s.bl=nn.ModuleList(Block(d,h,e,k,p) for _ in range(L)); s.hd=nn.Linear(d,V+1); s.inter=inter or L//2
    def forward(s,x,n):
        x=F.silu(s.c1(x[:,None])); x=F.silu(s.c2(s.dw(x))); x=s.p(s.pr(x.transpose(1,2).flatten(2))); n=(((n+1)//2)+1)//2; n=n.clamp(max=x.shape[1])
        m=torch.arange(x.shape[1],device=x.device)[None]<n[:,None]; it=None
        for i,b in enumerate(s.bl):
            x=b(x,m)
            if i+1==s.inter: it=s.hd(x)
        return s.hd(x),it,n
