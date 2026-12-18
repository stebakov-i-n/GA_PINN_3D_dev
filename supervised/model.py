"""CFD supervised network: FT encoder/MLP widths, direct v,p; no phi or PDE."""
import torch
import copy
from torch import nn

class WaveAct(nn.Module):
    def __init__(self):
        super().__init__(); self.w1=nn.Parameter(torch.ones(1)); self.w2=nn.Parameter(torch.ones(1))
    def forward(self,x): return self.w1*torch.sin(x)+self.w2*torch.cos(x)

class EncoderLayer(nn.Module):
    def __init__(self,width=256,heads=8):
        super().__init__()
        self.attn=nn.MultiheadAttention(width,heads,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(width,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,width))
    def forward(self,x):
        # FT uses inplace ReLU before each skip addition: keep identical values without inplace mutation.
        x=torch.relu(x); x=x+self.attn(x,x,x,need_weights=False)[0]
        x=torch.relu(x); return x+self.ff(x)

class ResBlock(nn.Module):
    def __init__(self,width):
        super().__init__(); self.net=nn.Sequential(nn.Linear(width,width),WaveAct(),nn.Linear(width,width)); self.act=WaveAct()
    def forward(self,x): return self.act(x+self.net(x))

class CFDModel(nn.Module):
    def __init__(self,width=256,layers=4,heads=8,blocks=3):
        super().__init__()
        self.embedding=nn.Embedding(5,width); self.linear_emb=nn.Linear(9,width)
        layer=EncoderLayer(width,heads)
        self.encoder=nn.ModuleList([copy.deepcopy(layer) for _ in range(layers)])
        self.cls_token=nn.Parameter(torch.randn(1,1,width)*.02)
        def head(n):return nn.Sequential(nn.Linear(width+12,width),*[ResBlock(width) for _ in range(blocks)],nn.Linear(width,n))
        self.velocity_head=head(3); self.pressure_head=head(1)
    def encode(self,cloud,labels,caps):
        x=self.linear_emb(torch.cat([cloud,caps[:,None].expand(-1,cloud.shape[1],-1)],-1))+self.embedding(labels)
        x=torch.cat([self.cls_token.expand(x.shape[0],-1,-1),x],1)
        for layer in self.encoder:x=layer(x)
        return torch.relu(x[:,0])
    def decode(self,cls,query,caps,geo,outlet_normal):
        n=query.shape[1]
        x=torch.cat([cls[:,None].expand(-1,n,-1),query,caps[:,None].expand(-1,n,-1),geo[:,None].expand(-1,n,-1)],-1)
        # CFD normals point outward; original HARD _s0_flip_caps uses inward cap normals.
        inward_normal=-outlet_normal
        signed_dist=((query-caps[:,None,3:])*inward_normal[:,None,:]).sum(-1,keepdim=True)
        return self.velocity_head(x),self.pressure_head(x)*signed_dist
    def forward(self,batch):
        return self.decode(self.encode(batch['cloud'],batch['labels'],batch['caps']),batch['query'],batch['caps'],batch['geo'],batch['outlet_normal'])
