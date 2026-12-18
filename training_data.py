"""Portable loading of the original phi cache; sampling remains in training_core."""
from pathlib import Path
import json
import torch
import training_core as default_core

class TrainingData(torch.utils.data.Dataset):
    def __init__(self,cache,cases,native=None):
        self.core=default_core if native is None else native
        core=self.core
        self.keys=list(cases);self.data=[];self.phi_stage=True
        for key in self.keys:
            base=Path(cache)/key
            phi=base.with_name(base.stem+'_phi.pt');interior=base.with_name(base.stem+'_interior.pt')
            if not phi.is_file() or not interior.is_file():
                raise FileNotFoundError(f'Build phi cache first: {key}')
            payload=torch.load(phi,map_location='cpu',weights_only=False)
            if not payload['params']['full_phi'] or payload['params']['odd']:
                raise ValueError(f'Full HARD cache (odd=False) required: {key}')
            x=dict(payload['x_dict'],interior=torch.load(interior,map_location='cpu',weights_only=False)[:100000].clone())
            item={k:payload[k] for k in ('phi_w_dict','phi_in_dict','phi_out_dict','n_dict','l','s_in','s_out')}
            item['x_dict']=x
            if core.SOFT_BC:
                # Native SOFT normalizes the inlet profile by the maximum over both caps.
                capmax=torch.maximum(item['phi_w_dict']['inlet'].max(),item['phi_w_dict']['outlet'].max())
                if not torch.isfinite(capmax) or capmax<=0:raise ValueError(f'Invalid inlet profile: {key}')
                item['phi_w_dict']=dict(item['phi_w_dict'])
                for cap in ('inlet','outlet'):item['phi_w_dict'][cap]=item['phi_w_dict'][cap]/capmax
            for cap in ('inlet','outlet'):
                item['v_mean_'+('in' if cap=='inlet' else 'out')]=torch.norm(item['phi_w_dict'][cap].mean()*item['n_dict'][cap])
            counts={'interior':core.INTERIOR_SIZE,'walls':core.WALLS_SIZE,'inlet':core.INLET_SIZE,'outlet':core.OUTLET_SIZE,'outerior':core.OUTERIOR_SIZE}
            for k,n in counts.items():
                if len(x[k])<n or len(item['phi_w_dict'][k])<n:raise ValueError(f'Insufficient cache points: {key}/{k}')
            self.data.append(item)
        core._s0_flip_caps(self,'train')
    def __len__(self):return 2*len(self.data)
    def __getitem__(self,index):
        core=self.core
        for seen in (core._h_seen,core._s0_seen):
            seen.append((id(self),int(index)))
            if len(seen)>4096:del seen[:-512]
        return core.sample_geometry(self,index)
