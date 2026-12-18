"""Fine-tune the pretrained HARD network on the historical full training split.
No external services. Epochs count complete passes over both flow directions.
"""
from pathlib import Path
import sys
if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8")
import argparse,copy,importlib,json,math,random,time,types
import numpy as np
import torch
import ft_native as c
import ft_defaults as defaults
import training_defaults as b_defaults
from training_data import TrainingData
from schedule import phase_a,phase_b
import hashlib

def recipe(epoch):
    if epoch<12000:return "A"
    if epoch<14000:return "BASE"
    if epoch<32000:return "COMBINED"
    return "COMBINED_NOH22"
from wall_flux import WallFlux

HERE=Path(__file__).resolve().parent

class JsonLogger:
    def __init__(self,path):self.path=Path(path)
    def report_scalar(self,title,series,value,iteration):
        with self.path.open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(group=title,metric=series,value=float(value),epoch=int(iteration)),allow_nan=False)+'\n')

class Trainer:
    def __init__(self,dataset,cache,out,seed=20261028,initial=None,cases=None):
        if not torch.cuda.is_available():raise RuntimeError('CUDA is required by the original higher-derivative training code.')
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.dataset_root=Path(dataset);self.cache=Path(cache);self.epoch=0;self.mode='A';self.history=[]
        torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
        importlib.reload(c)
        c.__dict__.update(c.PHASE_A_HELPERS)
        c.__dict__.update({k:v for k,v in vars(defaults).items() if not k.startswith('__')})
        c.H_OUT=str(self.out);c.H_END=42000;c._H_CALIB_FIXED=None
        c._h_norm={};c._h_parts={'epoch':None,'sums':{},'n':0};c._h_xp_gen={};c._h_xp_stats={'n':0}
        c._h_seen=[];c._s0_seen=[];c._s0={'switch_epoch':None,'switch_reason':None}
        c._s0_op={'sums':{},'n':0};c._s0_lb={'on':False};c._s0_rl={'lam':{},'L0':None,'Lp':None,'cur':{},'rng':random.Random(20261020),'n':0}
        c.H_W_CONT=2.;c.res_only_transition_pending=True;c.loss_fcn=torch.nn.MSELoss()
        c.logger=JsonLogger(self.out/'metrics.jsonl')
        cases=cases or json.loads((HERE/'data/ft_split.json').read_text(encoding='utf-8-sig'))['train']
        self.data=TrainingData(cache,cases,native=c);c.dataset_train=self.data
        self.model=c.GAPinn().cuda();c.ga_pinn=self.model
        saved=torch.get_rng_state(),torch.cuda.get_rng_state_all()
        self.model.f_wnet=torch.nn.Linear(self.model.linear_out_flow[-1].in_features,3).cuda()
        torch.set_rng_state(saved[0]);torch.cuda.set_rng_state_all(saved[1])
        torch.nn.init.zeros_(self.model.f_wnet.weight);torch.nn.init.zeros_(self.model.f_wnet.bias)
        self.model.forward=types.MethodType(c._h_forward_wnet,self.model)
        self.native_heads=c._h_heads_at;self.native_extra=c._h_extra_loss
        self.native_xpts=c._h_xpts_term;self.native_balance=c._s0_obj_terms
        flow=list(self.model.linear_out_flow.parameters());wnet=list(self.model.f_wnet.parameters());ids={id(p) for p in flow+wnet}
        self.optimizer=c.PhaseASOAP([dict(params=[p for p in self.model.parameters() if id(p) not in ids],lr=.0001),dict(params=flow,lr=.00001),dict(params=wnet,lr=.00001)],lr=.0001,betas=(.95,.95),weight_decay=0.,precondition_frequency=10)
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,phase_a)
        self.runtime=None;self.objective=None;self.wall=None;self.loader(15);self.bind()
        if initial is not None:
            if hashlib.sha256(Path(initial).read_bytes()).hexdigest()!="19804495503e19b96984e2eeb09f898ff591e2063707e7a403787066b0f31ef4":raise ValueError("Wrong published FT initialization")
            self.model.load_state_dict(torch.load(initial,map_location="cpu",weights_only=False))
    def loader(self,batch):
        c.B=batch
        c.loader_train=torch.utils.data.DataLoader(self.data,batch_size=batch,shuffle=True,num_workers=0)
    def bind(self):c.optimizer_all=self.optimizer;c.lr_scheduler_all=self.scheduler
    def enter_b(self,calibrate=True,with_wall=True):
        c.__dict__.update({k:v for k,v in vars(b_defaults).items() if not k.startswith("__")})
        c.__dict__.update(c.PHASE_B_HELPERS)
        self.model.forward=types.MethodType(c._h_forward_wnet,self.model)
        self.native_heads=c._h_heads_at;self.native_extra=c._h_extra_loss;self.native_xpts=c._h_xpts_term;self.native_balance=c._s0_obj_terms
        self.data.phi_stage=False;c.res_only_transition_pending=False
        c.H_W_MOM=21.;c.H_W_CONT=2.5;c.H_PHI_BND=.125
        c._s0.update(switch_epoch=12000,switch_reason='historical transition')
        for name,p in self.model.named_parameters():p.requires_grad_(name.startswith(('linear_out_flow.','linear_out_phi.','f_wnet.')))
        groups=[dict(params=list(getattr(self.model,n).parameters()),lr=lr) for n,lr in [('linear_out_flow',3e-5),('linear_out_phi',3e-5),('f_wnet',3e-4)]]
        self.optimizer=c.SOAP(groups,lr=3e-5,betas=(.95,.95),weight_decay=0.,precondition_frequency=10)
        self.model.stage11_pressure=copy.deepcopy(self.model.linear_out_flow)
        self.model.register_parameter('stage26_log_gain',torch.nn.Parameter(torch.zeros(1,device='cuda')))
        self.optimizer.add_param_group(dict(params=list(self.model.stage11_pressure.parameters()),lr=3e-5))
        self.optimizer.add_param_group(dict(params=[self.model.stage26_log_gain],lr=.001))
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,[lambda e,mul=mul:mul*phase_b(e) for mul in (1,1,1,3,1)])
        self.bind();self.loader(32)
        # Calibration uses the source's physical shared-pressure path, before splitting.
        if calibrate:
            c._h_calibrate()
            c._s0['obj']={'n2':c._s0_obj_calib()}
        rt=c.Stage11Runtime();rt.g=vars(c);rt.cfg={'mode':'MOM_RAD500','target_epoch':42000};rt.mode='MOM_RAD500';rt.generators={}
        rt.model=self.model;rt.batch=None;rt.training=False;rt.calibration={};rt.step_count=0;rt.explosions=0
        rt.original_heads=self.native_heads;rt.original_forward=self.model.forward
        rt.original_extra=self.native_extra;rt.original_residual=c._s0_loss_res
        base_pressure=rt.pressure;rt.pressure=lambda *a:base_pressure(*a)*c.early54_gain(self.model)
        self.model.forward=rt.forward;c._h_heads_at=rt.heads;c._s11=rt;self.runtime=rt
        if calibrate:rt.calibrate()
        self.wall=WallFlux(vars(c),rt,self.dataset_root) if with_wall else None
        if self.wall is not None:c._early22=self.wall
        self.set_objective('BASE' if with_wall else 'COMBINED_NOH22')
        if calibrate:
            torch.manual_seed(20261124);random.seed(20261124);np.random.seed(20261124)
    def set_objective(self,mode,saved=None):
        rt=self.runtime
        rt.momentum_extra=types.MethodType(c.Stage11Runtime.momentum_extra,rt)
        rt.backward_selected_momentum=types.MethodType(c.backward_base if mode=='BASE' else c.Stage11Runtime.backward_selected_momentum,rt)
        c._h_xpts_term=self.native_xpts;c._s0_obj_terms=self.native_balance
        c.do_train=lambda epoch:None  # Original adaptive class installs an observer wrapper; the loop below calls finish explicitly.
        cls=c.FiveTermObjective if mode=='COMBINED_NOH22' else c.SixTermObjective
        self.objective=cls(vars(c),rt,self.wall,'COMBINED' if mode=='COMBINED_NOH22' else mode)
        c._s58=self.objective;self.mode=mode
        if saved:
            o=self.objective
            for attr,key in [('mult','multipliers'),('grad_ema','gradient_ema'),('lam','lambdas'),('mu','penalties'),('v','constraint_square_ema')]:
                value=saved[key];setattr(o,attr,None if value is None else np.array(value))
            o.previous=saved['previous_augmented_loss'];o.state.update(saved);o.state['kind']=o.kind;o.persist()
    def regroup_a(self):
        # The historical 2000-epoch continuation restored weights only and restarted SOAP.
        wnet=list(self.model.f_wnet.parameters());ids={id(p) for p in wnet}
        groups=[dict(params=[p for p in self.model.parameters() if id(p) not in ids],lr=1e-4),dict(params=wnet,lr=1e-4)]
        self.optimizer=c.PhaseASOAP(groups,lr=1e-4,betas=(.95,.95),weight_decay=0.,precondition_frequency=10)
        fn=lambda e:max(0.,min(1.,(e-2000+1)/200))*phase_a(e)
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,fn)
        self.scheduler.last_epoch=2000
        for group in self.optimizer.param_groups:group['lr']=1e-4*fn(2000)
        self.scheduler._last_lr=[g['lr'] for g in self.optimizer.param_groups]
        self.loader(32);self.bind()
    def transition(self):
        if self.epoch==2000 and self.mode=="A" and len(self.optimizer.param_groups)==3:self.regroup_a()
        wanted=recipe(self.epoch)
        if wanted==self.mode:return
        if wanted=='BASE':self.enter_b();self.mode=wanted;return
        saved=copy.deepcopy(self.objective.state)
        if wanted=='CAPU':saved=None  # neutral six-term CAPU initialization.
        elif wanted=='COMBINED':saved['gradient_updates']=0
        elif wanted=='COMBINED_NOH22':
            for k in ('multipliers','gradient_ema','lambdas','penalties','constraint_square_ema'):
                if saved[k] is not None:saved[k]=saved[k][:5]
            saved['terms']=list(c.FiveTermObjective.names);saved['H22_alpha']=0.;saved['previous_augmented_loss']=None
            for k in ('last_constraints','last_objective','last_raw_terms'):saved.pop(k,None)
            if self.wall:self.wall.active=False
            vars(c).pop('_early22',None);self.wall=None
        self.set_objective(wanted,saved)
    def step(self):
        self.transition();self.bind();started=time.perf_counter()
        if self.runtime:
            self.objective.epoch=self.epoch;self.objective.records=[];self.objective.norm_records=[]
            if self.wall:self.wall.active=True
        fn=c.run_phase_a if self.mode=='A' else c.run_phase_b_noh22 if self.mode=='COMBINED_NOH22' else c.run_phase_b
        sums,_,_=fn(c.loader_train,self.epoch,True)
        if self.runtime:
            self.objective.finish()
            if self.wall:self.wall.active=False
        self.scheduler.step();self.epoch+=1
        row=dict(epoch=self.epoch,mode=self.mode,seconds=time.perf_counter()-started,lr=self.scheduler.get_last_lr(),**{k:v/len(c.loader_train) for k,v in sums.items()})
        self.history.append(row)
        with (self.out/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True);return row
    def state(self):
        rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),python=random.getstate(),numpy=np.random.get_state())
        if self.runtime:rng=self.runtime.rng_state()
        return dict(format='article-ft-v1',epoch=self.epoch,mode=self.mode,model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),scheduler=self.scheduler.state_dict(),history=self.history,
                    norms=c._h_norm,objectives=c._s0,rng=rng,adaptive=None if self.objective is None else self.objective.state,
                    runtime=None if self.runtime is None else dict(calibration=self.runtime.calibration,step_count=self.runtime.step_count,explosions=self.runtime.explosions))
    def save(self,path):
        path=Path(path);temp=path.with_suffix(path.suffix+'.tmp');torch.save(self.state(),temp);temp.replace(path)
    def load(self,path):
        a=torch.load(path,map_location='cpu',weights_only=False)
        if a['format']!='article-ft-v1':raise ValueError('Use a full checkpoint written by this release.')
        if a['mode']=='A' and a['epoch']>=2000:self.regroup_a()
        if a['mode']!='A':self.enter_b(calibrate=False,with_wall=a['mode']!='COMBINED_NOH22')
        self.model.load_state_dict(a['model'],strict=True);self.optimizer.load_state_dict(a['optimizer']);self.scheduler.load_state_dict(a['scheduler'])
        self.epoch=a['epoch'];self.history=a['history'];c._h_norm=a['norms'];c._s0=a['objectives']
        if self.runtime:
            self.set_objective(a['mode'],a['adaptive'])
            for k,v in a['runtime'].items():setattr(self.runtime,k,v)
            self.runtime.restore_rng(a['rng'])
        else:
            torch.set_rng_state(a['rng']['cpu']);torch.cuda.set_rng_state_all(a['rng']['cuda']);random.setstate(a['rng']['python']);np.random.set_state(a['rng']['numpy'])
        self.mode=a['mode'];self.bind()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,default=HERE/'runs/ft');p.add_argument('--epochs',type=int,default=42000);p.add_argument('--seed',type=int,default=20261028);p.add_argument('--save-every',type=int,default=500)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--initial-model',type=Path);group.add_argument('--resume',type=Path);a=p.parse_args()
    if not 0<a.epochs<=42000:p.error('Target epochs must be in 1..42000.')
    t=Trainer(a.dataset,a.cache,a.out,a.seed,initial=a.initial_model)
    if a.resume:t.load(a.resume)
    while t.epoch<a.epochs:
        t.step()
        if t.epoch%a.save_every==0 or t.epoch in (2000,12000,14000,32000) or t.epoch==a.epochs:t.save(a.out/f'checkpoint_{t.epoch:06d}.pt')
    torch.save(t.model.state_dict(),a.out/'model_final.pth')
if __name__=='__main__':main()
