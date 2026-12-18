"""Forward-only single-geometry adaptation, 139200 to 149200 epochs."""
from pathlib import Path
import sys
if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8")
import argparse,copy,json,random,types
import numpy as np
import torch
import train_hard as hard
import single_native
from wall_flux import WallFlux
c=hard.c
TARGET='0096_A_AO_COA/1_1.stl'

class Trainer(hard.Trainer):
    def transition(self):pass
    def setup_single(self,asset=None,reference=None):
        if self.epoch!=139200 and asset is None:raise ValueError('A new adaptation must start at epoch 139200.')
        rt=self.runtime;self.index=self.data.keys.index(TARGET)
        saved=rt.rng_state()
        try:
            if reference is None:
                torch.manual_seed(20261206105)
                reference=[x.unsqueeze(0) for x in self.data[self.index]]
            batch=[x.cuda() for x in reference]
            self.model.eval();rt.original_forward(batch[0],*batch[2:],pinn=True)
            if asset is None:token=self.model._h_cls.detach().clone();out=batch[2]
            else:
                token=asset['token'].cuda();out=asset['out'].cuda()
                if not torch.equal(batch[2],out):raise ValueError('CLS reference is not the selected forward geometry.')
                if not torch.allclose(self.model._h_cls,token,rtol=1e-5,atol=1e-6):raise ValueError('Fixed CLS does not match the source encoder/reference batch.')
            self.fixed=dict(token=token.cpu(),out=out.cpu(),geometry=TARGET,direction='forward')
            self.reference=[x.cpu() for x in reference]
            # The original cap means depend on the sampled cloud. Use the
            # reference centers for this single case, keeping the disk cache intact.
            from fixed_geometry import reference_centers
            caps = self.data.data[self.index]['n_dict']
            sampled = torch.cat((caps['inlet_center'], caps['outlet_center']))[None]
            ci, co = reference_centers(self.dataset_root, TARGET, 'forward', out.cpu(), sampled)
            caps.update(inlet_center=ci, outlet_center=co)
            single_native.install(c,self.model,token,out)
            subset=torch.utils.data.Subset(self.data,[self.index]*12)
            c.loader_train=torch.utils.data.DataLoader(subset,batch_size=3,shuffle=True,num_workers=0)
            c.AUGMENT_ROTATION=c.AUGMENT_PERMUTE=c.AUGMENT_REFLECT=False
            def check(module,args):
                value=args[0][...,:token.shape[-1]]
                if not torch.equal(value,token.expand_as(value)):raise RuntimeError('A head received an unfixed CLS.')
            for head in (self.model.linear_out_phi,self.model.linear_out_flow,self.model.stage11_pressure):head[0].register_forward_pre_hook(check)
        finally:rt.restore_rng(saved)
    def start(self,path,asset=None,reference=None):
        super().load(path)
        if self.epoch!=139200 or self.mode!='COMBINED_NOH22':raise ValueError('Expected the no-wall-flux HARD source at epoch 139200.')
        saved=copy.deepcopy(self.objective.state)
        for key,value in [('multipliers',1.),('lambdas',1.),('penalties',0.),('constraint_square_ema',0.)]:saved[key]=saved[key]+[value]
        if saved['gradient_ema'] is not None:saved['gradient_ema']=saved['gradient_ema']+[0.]
        saved.update(terms=list(c.SixTermObjective.names),H22_alpha=10000.,H22_gradient_ema_fresh=True)
        self.wall=WallFlux(vars(c),self.runtime,self.dataset_root);c._early22=self.wall
        self.set_objective('COMBINED',saved);self.objective.finish=types.MethodType(single_native.finish_adaptation,self.objective);self.setup_single(asset,reference)
        torch.save(self.fixed,self.out/'fixed_cls.pt');torch.save(self.reference,self.out/'fixed_cls_reference_batch.pt')
    def state(self):
        state=super().state();state.update(format='article-single-v1',fixed=self.fixed,reference=self.reference);return state
    def load(self,path):
        state=torch.load(path,map_location='cpu',weights_only=False)
        if state['format']!='article-single-v1':raise ValueError('Expected an adaptation checkpoint.')
        self.enter_b(calibrate=False,with_wall=True)
        self.model.load_state_dict(state['model']);self.optimizer.load_state_dict(state['optimizer']);self.scheduler.load_state_dict(state['scheduler'])
        self.epoch=state['epoch'];self.history=state['history'];c._h_norm=state['norms'];c._s0=state['objectives']
        self.set_objective('COMBINED',state['adaptive']);self.objective.finish=types.MethodType(single_native.finish_adaptation,self.objective)
        for key,value in state['runtime'].items():setattr(self.runtime,key,value)
        self.setup_single(state['fixed'],state['reference']);self.runtime.restore_rng(state['rng']);self.bind()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('runs/adaptation'));p.add_argument('--epochs',type=int,default=149200);p.add_argument('--save-every',type=int,default=500)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--source',type=Path);group.add_argument('--resume',type=Path)
    p.add_argument('--fixed-cls',type=Path);p.add_argument('--reference-batch',type=Path);a=p.parse_args()
    if not 139200<a.epochs<=149200:p.error('Target epochs must be in (139200,149200].')
    if bool(a.fixed_cls)!=bool(a.reference_batch):p.error('Provide both --fixed-cls and --reference-batch.')
    t=Trainer(a.dataset,a.cache,a.out)
    if a.resume:t.load(a.resume)
    else:
        load=lambda path:torch.load(path,map_location='cpu',weights_only=False) if path else None
        t.start(a.source,load(a.fixed_cls),load(a.reference_batch))
    while t.epoch<a.epochs:
        t.step()
        if t.epoch%a.save_every==0 or t.epoch==a.epochs:t.save(a.out/f'checkpoint_{t.epoch:06d}.pt')
    torch.save(t.model.state_dict(),a.out/'model_final.pth')
if __name__=='__main__':main()
