"""Fixed geometry samples, case-wise metrics; test is an explicit separate command."""
from collections import defaultdict
import numpy as np
import torch
from data import geometry_inputs,stack,fixed_seed

@torch.no_grad()
def evaluate(model,store,cfg,device,all_points=False):
    was_training=model.training;model.eval();rows=[]
    try:
        for row in store.rows:
            c=store.load(row);rng=np.random.default_rng(fixed_seed(row));base=geometry_inputs(c,cfg,rng,np.eye(3,dtype=np.float32));b=stack([base],device);cls=model.encode(b['cloud'],b['labels'],b['caps'])
            def fields(x):
                values=[]
                for j in range(0,len(x),cfg['evaluation_chunk']):
                    q=torch.as_tensor(x[j:j+cfg['evaluation_chunk']][None],device=device)
                    v,p=model.decode(cls,q,b['caps'],b['geo'],b['outlet_normal']);values.append(torch.cat([v,p],-1)[0].cpu().numpy())
                return np.concatenate(values)
            n=len(c['x']);ids=np.arange(n) if all_points else rng.choice(n,min(n,cfg['validation_points']),replace=False)
            pred=fields(c['x'][ids]);vin=float(c['vin']);ps=140*vin;v=pred[:,:3]*vin;p=pred[:,3]*ps;refp=c['p'][ids,0];refv=c['v'][ids];dp=float(np.ptp(c['p']))
            metrics=dict(CFD_vector_nmae=float(np.linalg.norm(v-refv,axis=1).mean()/vin),CFD_speed_nmae=float(np.abs(np.linalg.norm(v,axis=1)-np.linalg.norm(refv,axis=1)).mean()/vin),pressure_scaled_mae=float(np.abs(p-refp).mean()/ps),pressure_mae_pa=float(np.abs(p-refp).mean()))
            metrics['CFD_pressure_nmae']=float(np.abs(p-refp).mean()/dp) if dp>1e-12 else None
            w=fields(c['wall_x'])[:,:3]*vin;wi=c['wall_area'].astype(np.float64);wi/=wi.sum();vn=(w*c['wall_normal']).sum(1)
            inlet=fields(c['inlet_x'])[:,:3]*vin;ia=c['inlet_area'].astype(np.float64);ia/=ia.sum()
            metrics['BC_inlet']=float((ia[:,None]*(inlet-c['inlet_v'])**2).sum()/3)
            metrics.update(BC_wall_mse=float((wi[:,None]*w*w).sum()/3),wall_speed_over_Vin=float((wi*np.linalg.norm(w,axis=1)).sum()/vin),wall_abs_flux_over_Qin=float((np.abs(vn)*c['wall_area']).sum()/(vin*float(c['area_m2']))),inlet_vector_nmae=float((ia*np.linalg.norm(inlet-c['inlet_v'],axis=1)).sum()/vin))
            metrics['selection_score']=metrics['CFD_vector_nmae']+metrics['pressure_scaled_mae']
            rows.append(dict(geometry=row['geometry'],direction=row['direction'],id=row['id'],cells_evaluated=len(ids),metrics=metrics))
        grouped=defaultdict(list)
        for r in rows:grouped[r['geometry']].append(r['metrics'])
        summary={}
        for key in rows[0]['metrics']:
            vals=[np.mean([m[key] for m in g if m[key] is not None]) for g in grouped.values() if any(m[key] is not None for m in g)]
            summary[key]=float(np.mean(vals)) if vals else None
        return dict(summary=summary,cases=rows,aggregation='equal geometry mean; equal available directions within geometry',all_points=all_points,model_selection_uses_test=False)
    finally:model.train(was_training)
