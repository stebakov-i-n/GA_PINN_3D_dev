"""Build original phi/point caches separately from the six STL bundles."""
from pathlib import Path
import argparse,json,random
import numpy as np
import torch
import geometry
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=HERE/'data/stl');p.add_argument('--case');p.add_argument('--cases',type=Path,help='JSON list or split mapping');p.add_argument('--split',default='train');p.add_argument('--cache',type=Path,default=HERE/'cache');p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,default=20261215);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    dataset=a.dataset.resolve();cache=a.cache.resolve();cache.mkdir(parents=True,exist_ok=True)
    cases=[a.case] if a.case else json.loads((a.cases or HERE/'data/train.json').read_text(encoding='utf-8-sig'))
    if isinstance(cases,dict):cases=cases[a.split]
    original_save,original_load=torch.save,torch.load
    def cache_path(path):
        path=Path(path).resolve()
        if path.is_relative_to(dataset) and path.suffix=='.pt':
            dest=cache/path.relative_to(dataset);dest.parent.mkdir(parents=True,exist_ok=True);return dest
        return path
    def save(obj,path,*args,**kwargs):return original_save(obj,cache_path(path),*args,**kwargs)
    def load(path,*args,**kwargs):return original_load(cache_path(path),*args,**kwargs)
    geometry.phi_cache_path=lambda path:str(cache_path(Path(path).with_name(Path(path).stem+'_phi.pt')))
    torch.save,torch.load=save,load
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    reports=[]
    try:
        for case in cases:
            stl=(dataset/case).resolve()
            if not stl.is_relative_to(dataset) or not stl.is_file():raise ValueError(case)
            kwargs=dict(odd=False,device=a.device,gen_p=True,full_phi=True)
            if a.smoke:kwargs.update(n=16,n_interior=4096,n_interior_phi=128,n_outerior=512,n_walls=128,n_inlet=64,n_outlet=64)
            cached=[cache/Path(case).with_name(Path(case).stem+suffix+'.pt') for suffix in ('_interior','_outerior','_phi')]
            exists=[f.is_file() for f in cached]
            if any(exists) and not all(exists):
                raise RuntimeError(f'Incomplete cache for {case}; choose a new --cache directory.')
            if all(exists):
                params=original_load(cached[2],map_location='cpu',weights_only=False)['params']
                expected={'n_interior_phi':128 if a.smoke else 100000,'n_walls':128 if a.smoke else 100000,'n_inlet':64 if a.smoke else 20000,'n_outlet':64 if a.smoke else 20000,'full_phi':True,'odd':False,'truncate_outerior':True}
                if any(params.get(k)!=v for k,v in expected.items()):
                    raise RuntimeError(f'Different cache parameters for {case}; choose a new --cache directory.')
                kwargs['gen_p']=False  # Never regenerate interior while reusing phi computed at old points.
            item=geometry.load_stl(str(stl),**kwargs)
            for values in item['phi_w_dict'].values():assert torch.isfinite(values).all()
            reports.append(dict(case=case,smoke=a.smoke,seed=a.seed,full_phi=True,point_counts={k:len(v) for k,v in item['x_dict'].items()}))
            del item
    finally:torch.save,torch.load=original_save,original_load
    (cache/'generation.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports,indent=2))
if __name__=='__main__':main()
