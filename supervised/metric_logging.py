"""Observation-only metrics; training objective, LR and model selection remain unchanged."""
from pathlib import Path
from contextlib import contextmanager
import copy,json,random,hashlib
import numpy as np
import torch
from data import CaseStore
from evaluate import evaluate

HERE=Path(__file__).resolve().parent
TRAIN6_ROOT=None

def report(logger,title,values,epoch):
    if logger:
        for k,v in values.items():
            if v is not None:logger.report_scalar(title,k,float(v),iteration=int(epoch))

def log_epoch(logger,row):
    report(logger,'Supervised loss',dict(total=row['loss'],**row['terms']),row['epoch'])
    report(logger,'Learning Rate',{k:row['lr'] for k in ('lr_encoder','lr_flow','lr_pressure')},row['epoch'])

def canonical(summary):
    result=dict(summary)
    if 'BC_wall_mse' in result:result['BC_wall']=result.pop('BC_wall_mse')
    return result

@contextmanager
def observation_state(model):
    cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [];nr=np.random.get_state();py=random.getstate();mode=model.training
    try:yield
    finally:
        model.train(mode);torch.set_rng_state(cpu)
        if cuda:torch.cuda.set_rng_state_all(cuda)
        np.random.set_state(nr);random.setstate(py)

@torch.no_grad()
def train6(model,device,chunk=4096):
    root=Path(TRAIN6_ROOT);manifest=json.loads((root/'manifest.json').read_text(encoding='utf8'));rows=[]
    with observation_state(model):
        model.eval()
        for row in manifest['records']:
            path=root/row['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
            with np.load(path,allow_pickle=False) as z:c={k:z[k] for k in z.files}
            errors=[]
            for i in range(4):
                dtype=next(model.parameters(),torch.empty((),dtype=torch.float32)).dtype
                b={k:torch.as_tensor(c[k][i:i+1],device=device,dtype=torch.long if k=='labels' else dtype) for k in ('cloud','labels','caps','geo','outlet_normal')};cls=model.encode(b['cloud'],b['labels'],b['caps']);sv=sp=0.
                for j in range(0,len(c['query']),chunk):
                    q=torch.as_tensor(c['query'][None,j:j+chunk],device=device,dtype=dtype);v,p=model.decode(cls,q,b['caps'],b['geo'],b['outlet_normal']);v=v[0].cpu().numpy()*float(c['vin']);p=p[0,:,0].cpu().numpy()*(140*float(c['vin']))
                    sv+=np.abs(np.linalg.norm(v,axis=1)-c['speed'][j:j+chunk]).sum()/float(c['vin']);sp+=np.abs(p-c['pressure'][j:j+chunk]).sum()/float(c['dp'])
                errors.append([sv/len(c['query']),sp/len(c['query'])])
            rows.append(dict(geometry=row['geometry'],qualified=row['qualified'],draws=errors,mean=np.mean(errors,axis=0).tolist(),CFD_sha256=row['CFD_sha256']))
    assert len(rows)==6
    all_mean=np.mean([r['mean'] for r in rows],axis=0);qualified=np.mean([r['mean'] for r in rows if r['qualified']],axis=0)
    summary=dict(CFD_speed_nmae_train6=float(all_mean[0]),CFD_pressure_nmae_train6=float(all_mean[1]),CFD_speed_nmae=float(qualified[0]),CFD_pressure_nmae=float(qualified[1]))
    return dict(summary=summary,segments=rows,protocol=manifest['protocol'],cloud_sampling=manifest['cloud_sampling'],diagnostic_only=True)

def write(path,result):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8');temp.replace(path)

def observe(model,data,cfg,device,logger,out,epoch,val=None,uploads=None,full_train=True,additional_val_only=False):
    with observation_state(model):
        if val is None:val=evaluate(model,CaseStore(data,'val'),cfg,device)
        report(logger,'eval_val',{'BC_inlet':val['summary']['BC_inlet']} if additional_val_only else canonical(val['summary']),epoch)
        debug=train6(model,device,cfg['evaluation_chunk']) if TRAIN6_ROOT is not None else {'summary':{},'available':False};report(logger,'eval_train',debug['summary'],epoch)
        result=dict(epoch=epoch,debug_train6=debug,val=val,training_unchanged=True)
        if full_train:
            tr=evaluate(model,CaseStore(data,'train'),cfg,device);values=canonical(tr['summary'])
            # Unqualified CFD names retain HARD's legacy reference subset meaning.
            values={k+'_fulltrain' if k.startswith('CFD_') else k:v for k,v in values.items()}
            report(logger,'eval_train',values,epoch);result['full_train']=tr
        path=out/f'observations_{epoch:06d}.json';write(path,result)
        if uploads:uploads.add('observations_latest',path)
        print('OBSERVATIONS',epoch,json.dumps(debug['summary']),flush=True)
    return result

def resume_observations(model,data,cfg,device,logger,out,start,history,resume,uploads):
    if not start or resume is None:return
    # Replay only genuine recorded values, with their original actual epoch.
    for row in history:
        if row.get('type')=='validation':report(logger,'eval_val',canonical(row['summary']),row['epoch'])
        elif 'terms' in row:log_epoch(logger,row)
    with observation_state(model):
        shadow=None;seen=set()
        for name in ['initial.pt','best.pt']:
            path=Path(resume).parent/name
            if not path.exists():continue
            state=torch.load(path,map_location='cpu',weights_only=False);ep=state['epoch']
            if ep>=start or ep in seen:continue
            seen.add(ep)
            if shadow is None:shadow=copy.deepcopy(model)
            shadow.load_state_dict(state['model']);del state
            observe(shadow,data,cfg,device,logger,out,ep,uploads=uploads,full_train=False,additional_val_only=any(r.get('type')=='validation' and r['epoch']==ep for r in history))
        if shadow is not None:del shadow
        observe(model,data,cfg,device,logger,out,start,uploads=uploads)
