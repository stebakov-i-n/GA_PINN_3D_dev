"""Predict physical velocity (m/s) and pressure (Pa) at supplied coordinates."""
from pathlib import Path
import argparse,copy,json,types
import numpy as np
import torch
from stl import mesh
import neural,inference,training_core as core

HERE=Path(__file__).resolve().parent

def load_model(path,device):
    state=torch.load(path,map_location=device,weights_only=False)
    fixed=state.get('fixed') if isinstance(state,dict) else None
    if isinstance(state,dict) and 'model' in state:state=state['model']
    soft=not any(k.startswith('linear_out_phi.') for k in state)
    if soft:
        import soft_native
        m=soft_native.GAPinn().to(device)
    else:
        m=neural.GAPinn().to(device);m.f_wnet=torch.nn.Linear(256,3).to(device)
    if 'stage26_log_gain' in state:m.register_parameter('stage26_log_gain',torch.nn.Parameter(torch.zeros(1,device=device)))
    if any(k.startswith('stage11_pressure.') for k in state):m.stage11_pressure=copy.deepcopy(m.linear_out_flow)
    m.load_state_dict(state,strict=True);m.soft=soft;m.eval();m.requires_grad_(False)
    if fixed:m._single_fixed_cls=fixed['token'].to(device);m._single_fixed_out=fixed['out'].to(device)
    return m

def geometry_input(dataset,cache,key,direction,device,seed):
    base=Path(cache)/key;p=torch.load(base.with_name(base.stem+'_phi.pt'),map_location='cpu',weights_only=False)
    points=torch.load(base.with_name(base.stem+'_interior.pt'),map_location='cpu',weights_only=False)[:100000]
    agg=dict(p,x_dict=dict(p['x_dict'],interior=points))
    core._s0_flip_caps(types.SimpleNamespace(keys=[key],data=[agg]),'prediction')
    inlet,outlet=('inlet','outlet') if direction=='forward' else ('outlet','inlet')
    generator=torch.Generator().manual_seed(seed)
    clouds=[];labels=[]
    for label,(kind,count) in enumerate([('interior',500),('walls',250),(inlet,100),(outlet,100),('outerior',250)]):
        a=agg['x_dict'][kind];idx=torch.randperm(len(a),generator=generator)[:count];clouds.append(a[idx]);labels.append(torch.full((len(idx),),label,dtype=torch.long))
    tensor=lambda value:torch.as_tensor(value,dtype=torch.float32,device=device)
    nd=agg['n_dict'];out=tensor(torch.cat((nd[inlet+'_center'],nd[outlet+'_center'])))[None]
    g=dict(out=out,length=tensor(agg['l']).reshape(1,1,1),area=tensor(agg['s_in' if inlet=='inlet' else 's_out']).reshape(1,1,1),phi_w_dict={'inlet':tensor(agg['phi_w_dict'][inlet])},ci=tensor(nd[inlet+'_center']).reshape(1,1,3),co=tensor(nd[outlet+'_center']).reshape(1,1,3),ni=tensor(nd[inlet]).reshape(1,1,3),no=tensor(nd[outlet]).reshape(1,1,3))
    g['capmax']=tensor(torch.maximum(agg['phi_w_dict']['inlet'].max(),agg['phi_w_dict']['outlet'].max()))
    vertices=mesh.Mesh.from_file(str(Path(dataset)/key)).vectors.reshape(-1,3)
    center_m=(vertices.min(0)+vertices.max(0))/2/100
    return tensor(torch.cat(clouds))[None],torch.cat(labels).to(device)[None],g,center_m

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',type=Path,required=True);p.add_argument('--fixed-cls',type=Path);p.add_argument('--case',required=True);p.add_argument('--points',type=Path,required=True,help='NPZ with xyz_m: N x 3 physical coordinates');p.add_argument('--out',type=Path,required=True);p.add_argument('--dataset',type=Path,default=HERE/'data/stl');p.add_argument('--cache',type=Path,default=HERE/'cache');p.add_argument('--direction',choices=('forward','reverse'),default='forward');p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--seed',type=int,default=20261207);a=p.parse_args()
    model=load_model(a.weights,a.device);cloud,labels,g,center=geometry_input(a.dataset,a.cache,a.case,a.direction,a.device,a.seed)
    if a.fixed_cls:
        fixed=torch.load(a.fixed_cls,map_location=a.device,weights_only=False);model._single_fixed_cls=fixed['token'];model._single_fixed_out=fixed['out']
    if hasattr(model, '_single_fixed_out'):
        from fixed_geometry import reference_centers
        ci, co = reference_centers(a.dataset, a.case, a.direction, model._single_fixed_out, g['out'])
        g.update(out=model._single_fixed_out, ci=ci.view(1,1,3), co=co.view(1,1,3))
    z=inference.encode(model,cloud,labels,g['out']);xyz=np.load(a.points)['xyz_m'];x=(xyz-center)/(2*float(g['length'].item()))
    velocity,pressure=inference.fields(model,z,x,g)
    a.out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.out,xyz_m=xyz,velocity_m_s=velocity,pressure_pa=pressure)
    print(json.dumps(dict(output=str(a.out),points=len(xyz),direction=a.direction)))
if __name__=='__main__':main()
