"""Deterministic split-aware sampling; rotation acts on geometry AND velocities."""
from pathlib import Path
from collections import OrderedDict,defaultdict
import json,hashlib
import numpy as np
import torch

VREF=(8.33e-5/3e-4)*np.sqrt(2e-5/3e-4)
from source_augmentation import random_rotation_matrices, random_reflection_matrices, random_axis_permutation_matrices

def rotation(rng):
    # Original HARD transforms and composition; torch RNG is checkpointed by train.py.
    t=random_rotation_matrices(1,'cpu')
    t=random_reflection_matrices(1,'cpu') @ t
    t=random_axis_permutation_matrices(1,'cpu') @ t
    return t[0].numpy()

def sample_indices(rng,n,k,weights=None):
    p=None if weights is None else weights.astype(np.float64)/weights.astype(np.float64).sum()
    return rng.choice(n,k,replace=k>n or p is not None,p=p)
def fixed_seed(row,offset=0):return int(hashlib.sha256(row['id'].encode()).hexdigest()[:8],16)+offset

class CaseStore:
    def __init__(self,root,split,cache_cases=4):
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text(encoding='utf-8-sig'))
        assert not self.manifest.get('partial'), 'Partial preparation cannot train/evaluate'
        self.rows=[r for r in self.manifest['records'] if r['split']==split]
        assert self.rows, 'Empty split: '+split
        self.cache=OrderedDict();self.cache_cases=cache_cases
        self.groups=defaultdict(list)
        for r in self.rows:self.groups[r['geometry']].append(r)
        self.geometry_keys=sorted(self.groups)
    def load(self,row):
        key=row['id']
        if key not in self.cache:
            with np.load(self.root/row['file'],allow_pickle=False) as z:self.cache[key]={k:z[k] for k in z.files}
        self.cache.move_to_end(key)
        while len(self.cache)>self.cache_cases:self.cache.popitem(last=False)
        return self.cache[key]
    def random_row(self,rng):
        group=self.groups[self.geometry_keys[int(rng.integers(len(self.geometry_keys)))]]
        return group[int(rng.integers(len(group)))]

def geometry_inputs(c,cfg,rng,rot):
    xs=[];labels=[]
    for i,(name,count) in enumerate(zip(('interior','wall','inlet','outlet','outerior'),cfg['cloud_counts'])):
        pool=c['cloud_'+name];xs.append(pool[sample_indices(rng,len(pool),count)]@rot.T);labels.extend([i]*count)
    geo=np.log10(np.array([float(c['area_m2'])/2e-5,float(c['vin'])/VREF,float(c['length_m'])/.028],np.float64)).astype(np.float32)
    return dict(cloud=np.concatenate(xs),labels=np.array(labels,np.int64),caps=(c['caps'].reshape(2,3)@rot.T).reshape(6),geo=geo,outlet_normal=c['pressure_outlet_normal']@rot.T)

def sample_case(c,cfg,rng,augment=True):
    rot=rotation(rng) if augment else np.eye(3,dtype=np.float32)
    b=geometry_inputs(c,cfg,rng,rot);nv,nw,ni,no=cfg['query_counts'];vin=float(c['vin']);ps=140*vin
    iv=sample_indices(rng,len(c['x']),nv);iw=sample_indices(rng,len(c['wall_x']),nw,c['wall_area']);ii=sample_indices(rng,len(c['inlet_x']),ni,c['inlet_area']);io=sample_indices(rng,len(c['outlet_x']),no,c['outlet_area'])
    b['query']=np.concatenate([c['x'][iv],c['wall_x'][iw],c['inlet_x'][ii],c['outlet_x'][io]])@rot.T
    b['target_v']=c['v'][iv]@rot.T/vin;b['target_p']=c['p'][iv]/ps;b['target_inlet']=c['inlet_v'][ii]@rot.T/vin
    return b

def stack(batch,device):
    return {k:torch.as_tensor(np.stack([b[k] for b in batch]),device=device) for k in batch[0]}

def loss_parts(model,b,cfg):
    v,p=model(b);nv,nw,ni,no=cfg['query_counts'];w=slice(nv,nv+nw);i=slice(nv+nw,nv+nw+ni);o=slice(nv+nw+ni,None)
    terms=dict(velocity=(v[:,:nv]-b['target_v']).square().sum(-1).mean(),pressure=(p[:,:nv]-b['target_p']).square().mean(),wall=v[:,w].square().sum(-1).mean(),inlet=(v[:,i]-b['target_inlet']).square().sum(-1).mean(),outlet_pressure=p[:,o].square().mean())
    return sum(cfg['loss_weights'][k]*x for k,x in terms.items()),terms
