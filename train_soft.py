"""BC-PINN training with the published curriculum and continuation schedule."""
from pathlib import Path
import sys
if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8")
import argparse,copy,importlib,json,random,time,types
import numpy as np
import torch
import soft_native as c
from training_data import TrainingData
from train_hard import JsonLogger
from wall_flux import WallFlux
HERE=Path(__file__).resolve().parent


def pde_interval(epoch):
    if epoch<90000:return 1
    if epoch<104500:return 2
    if epoch<120000:return 3
    if epoch<120500:return 4
    if epoch<135000:return 6
    return 10


def lr_factor(epoch):
    return c.soft68_lr_factor(epoch) if epoch<=15000 else c.soft71_lr(epoch)/1e-3


class Trainer:
    def __init__(self,dataset,cache,out,seed=20261129):
        if not torch.cuda.is_available():raise RuntimeError('CUDA is required.')
        importlib.reload(c)
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.dataset_root=Path(dataset);self.cache=Path(cache);self.epoch=0;self.mode='CURRICULUM';self.history=[]
        torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
        c.H_OUT=str(self.out);c.H_END=150000;c._h_seen=[];c._s0_seen=[];c._soft71_wall_records=[];c._s0={};c._s0_lb={'on':False}
        c._s0_loss_res=lambda res:sum(x.square().mean() for x in res)
        c.logger=JsonLogger(self.out/'metrics.jsonl')
        cases=json.loads((HERE/'data/train.json').read_text(encoding='utf-8-sig'))
        self.data=TrainingData(cache,cases,native=c);c.dataset_train=self.data
        c.loader_train=torch.utils.data.DataLoader(self.data,batch_size=3,shuffle=True,num_workers=0)
        self.model=c.GAPinn().cuda();c.ga_pinn=self.model
        self.model.stage11_pressure=copy.deepcopy(self.model.linear_out_flow)
        self.model.register_parameter('stage26_log_gain',torch.nn.Parameter(torch.zeros(1,device='cuda')))
        exclude={id(p) for m in (self.model.linear_out_flow,self.model.stage11_pressure) for p in m.parameters()}|{id(self.model.stage26_log_gain)}
        groups=[dict(params=[p for p in self.model.parameters() if id(p) not in exclude],lr=.001),dict(params=list(self.model.linear_out_flow.parameters()),lr=.001),dict(params=list(self.model.stage11_pressure.parameters()),lr=.003),dict(params=[self.model.stage26_log_gain],lr=.001)]
        self.optimizer=c.SOAP(groups,lr=.001,betas=(.95,.95),weight_decay=0.,precondition_frequency=10)
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,lr_factor)
        rt=c._SoftCurrState();rt.g=vars(c);rt.cfg={'target_epoch':150000};rt.model=self.model
        rt.generators={};rt.calibration={};rt.step_count=0;rt.explosions=0;rt.sums={};rt.batches=0;rt.diagnostic_epoch=None
        rt.groups={'encoder':groups[0]['params'],'flow':groups[1]['params']};rt.batch=None;rt.training=True
        self.runtime=rt;self.bind()
    def bind(self):
        c.optimizer_all=self.optimizer;c.lr_scheduler_all=self.scheduler;c._sc=self.runtime
    def enter_main(self,calibrate=True):
        old=self.runtime;rt=c.Soft71Main();rt.__dict__.update(old.__dict__)
        rt.mode='MAIN';rt.cfg.update(source_epoch=15000,boundary_package=dict(source_epoch=15000,ramp_epochs=1,extra_points=dict(wall=250,inlet=100),candidate_multiplier=4))
        rt.heads=c._h_heads_at;rt.shared=[p for name,p in self.model.named_parameters() if p.requires_grad and not name.startswith(('stage11_pressure.','stage26_log_gain'))]
        rt.bc_batches=0;rt.bc_stats={};rt.normal_cache={};rt.area_cache={};rt.alpha=None;rt.adapt=None;rt.T=None
        rt.microbatch_index=0;rt.pde103_counts=[0,0];rt.pde103_first_batches=[]
        geometry=WallFlux(vars(c),rt,self.dataset_root)
        for ix,record in geometry.cache.items():
            rt.normal_cache[ix]=record['normal'].cpu();rt.area_cache[ix]=geometry.geo[record['prefix']+'wall_area']
        self.runtime=rt;self.mode='MAIN';self.bind();self.configure_sampling()
        if calibrate:rt.calibrate_main()
    def configure_sampling(self):
        if self.mode!='MAIN':return
        fn=c.raw_full_rad if self.epoch<75000 else c.raw_half if self.epoch<90000 else c.raw_full
        self.runtime.raw=types.MethodType(fn,self.runtime)
        interval=pde_interval(self.epoch)
        c.soft103_pde_enabled=lambda step:step%interval==0
    def step(self):
        if self.epoch>=15000 and self.mode=='CURRICULUM':self.enter_main()
        self.configure_sampling();self.bind();rt=self.runtime;started=time.perf_counter()
        if self.mode=='MAIN':rt.adapt.records=[];rt.adapt.norm_records=[]
        fn=c.run_curriculum if self.mode=='CURRICULUM' else c.run_main
        sums,_,_=fn(c.loader_train,self.epoch,True)
        if self.mode=='MAIN':rt.adapt.finish()
        rt.step_count+=len(c.loader_train)//2;rt.sums={};rt.batches=0
        self.scheduler.step();self.epoch+=1
        row=dict(epoch=self.epoch,mode=self.mode,seconds=time.perf_counter()-started,lr=self.scheduler.get_last_lr(),**{k:v/len(c.loader_train) for k,v in sums.items()})
        self.history.append(row)
        with (self.out/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True);return row
    def state(self):
        rt=self.runtime
        return dict(format='article-soft-v1',epoch=self.epoch,mode=self.mode,model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),scheduler=self.scheduler.state_dict(),history=self.history,rng=rt.rng_state(),step_count=rt.step_count,
                    alpha=getattr(rt,'alpha',None),calibration=rt.calibration,adaptive=None if self.mode=='CURRICULUM' else copy.deepcopy(rt.adapt.state))
    def save(self,path):
        path=Path(path);temp=path.with_suffix(path.suffix+'.tmp');torch.save(self.state(),temp);temp.replace(path)
    def load(self,path):
        a=torch.load(path,map_location='cpu',weights_only=False)
        if a['format']!='article-soft-v1':raise ValueError('Expected a full BC-PINN checkpoint from this release.')
        self.epoch=a['epoch']
        if a['mode']=='MAIN':self.enter_main(calibrate=False)
        self.model.load_state_dict(a['model']);self.optimizer.load_state_dict(a['optimizer']);self.scheduler.load_state_dict(a['scheduler']);self.history=a['history']
        rt=self.runtime;rt.step_count=a['step_count'];rt.calibration=a['calibration']
        if a['mode']=='MAIN':
            rt.alpha=a['alpha'];rt.adapt=c.Soft71Adaptive(vars(c),rt,a['adaptive']['reference']);rt.adapt.restore(a['adaptive'])
        rt.restore_rng(a['rng']);self.configure_sampling();self.bind()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,default=HERE/'runs/soft');p.add_argument('--epochs',type=int,default=150000);p.add_argument('--resume',type=Path);p.add_argument('--seed',type=int,default=20261129);p.add_argument('--save-every',type=int,default=500);a=p.parse_args()
    if not 0<a.epochs<=150000:p.error('Target epochs must be in 1..150000.')
    t=Trainer(a.dataset,a.cache,a.out,a.seed)
    if a.resume:t.load(a.resume)
    while t.epoch<a.epochs:
        t.step()
        if t.epoch%a.save_every==0 or t.epoch in (15000,75000,90000,104500,120000,120500,135000) or t.epoch==a.epochs:t.save(a.out/f'checkpoint_{t.epoch:06d}.pt')
    torch.save(t.model.state_dict(),a.out/'model_final.pth')
if __name__=='__main__':main()
