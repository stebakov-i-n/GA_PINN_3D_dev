"""Field evaluation functions used by the final article; geometry inputs are explicit."""
import torch
import numpy as np
def vin(area):return (8.33e-5/3e-4)*torch.sqrt(area/3e-4)

def encode(m,x,labels,out):
 with torch.no_grad():
  if hasattr(m,'_single_fixed_cls'):
   assert torch.equal(out,m._single_fixed_out.expand_as(out)), 'fixed CLS geometry mismatch'
   return m._single_fixed_cls.detach()
  emb=m.linear_emb(torch.cat([x,out[:,None,:].expand(-1,len(x[0]),-1)],-1))+m.embedding(labels)
  return m.encoder(torch.cat([m.cls_token,emb],1))[:,0:1].detach()

def heads(m,z,x,g,derivatives=False):
 xg=(x*2*g['length']).detach().requires_grad_(derivatives);cn=xg/(2*g['length']);K=x.shape[1]
 out=g['out'][:,None,:].expand(-1,K,-1);area=g['area'];l=g['length'];U=vin(area)
 xi=torch.cat([torch.log10(area/2e-5),torch.log10(U/vin(torch.tensor(2e-5))),torch.log10(2*l/.028)],-1).expand(-1,K,-1)
 h=m.linear_out_flow[:-1](torch.cat([z.expand(-1,K,-1),cn,out,xi],-1));pred=m.linear_out_flow[-1](h)
 mean=g['phi_w_dict']['inlet'].mean()
 if m.soft:
  # Native full_phi=False uses the maximum over both caps. Re-express the
  # same fixed geometry reference cache in that convention, never fit to CFD.
  mean=mean/g['capmax'];v=pred[...,:3]*(U/mean)
 else:
  phi=m.linear_out_phi(torch.cat([z.expand(-1,K,-1),cn,out],-1))
  phi2=phi*(-2*((cn-g['ci'])*g['ni']).sum(-1,keepdim=True))
  v=((pred[...,:3]*phi2+phi)*g['ni']+phi2*m.f_wnet(h))*(U/mean)
 praw=m.stage11_pressure(torch.cat([z.expand(-1,K,-1),cn,out,xi],-1))[...,3:4] if hasattr(m,'stage11_pressure') else pred[...,3:]
 p=praw*((cn-g['co'])*g['no']).sum(-1,keepdim=True)*(140*U)
 if hasattr(m,'stage26_log_gain'):p=p*torch.exp(np.log(2.)*torch.tanh(m.stage26_log_gain[0]))
 return v,p,xg

def residuals(v,p,x):
 grads=[torch.autograd.grad(v[...,i].sum(),x,create_graph=True,retain_graph=True)[0] for i in range(3)]
 gp=torch.autograd.grad(p.sum(),x,retain_graph=True)[0]
 rs=[]
 for i in range(3):
  lap=sum(torch.autograd.grad(grads[i][...,j].sum(),x,retain_graph=True)[0][...,j] for j in range(3))
  rs.append((v*grads[i]).sum(-1)-(.003/1050)*lap+gp[...,i]/1050)
 rs.append(sum(grads[i][...,i] for i in range(3)))
 return [float(r.square().mean()) for r in rs]

def fields(m,z,x,g,chunk=2048):
 vs=[];ps=[]
 with torch.no_grad():
  for a in range(0,len(x),chunk):
   v,p,_=heads(m,z,torch.as_tensor(x[a:a+chunk],dtype=torch.float32,device=next(m.parameters()).device)[None],g)
   vs.append(v[0].cpu().numpy());ps.append(p[0,:,0].cpu().numpy())
 return np.concatenate(vs),np.concatenate(ps)