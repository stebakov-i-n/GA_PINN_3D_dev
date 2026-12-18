"""CFD-supervised training with local checkpoints and JSON logs."""
from pathlib import Path
import argparse,hashlib,json,math,os,random,sys,time,shutil
import numpy as np
import torch
from model import CFDModel
from data import CaseStore,sample_case,stack,loss_parts
from evaluate import evaluate
import metric_logging as ml
from schedule import lr_at,epoch_batches
from soap_optimizer import SOAP

HERE=Path(__file__).resolve().parent

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def atomic_json(path,value):
    path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(temp,path)
def save(path,state):
    temp=path.with_suffix('.part');torch.save(state,temp);os.replace(temp,path)
def rng_state(rng):
    return dict(numpy=rng.bit_generator.state,torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],python=random.getstate())
def restore_rng(state,rng):
    rng.bit_generator.state=state['numpy'];torch.set_rng_state(state['torch']);random.setstate(state['python'])
    if state['cuda'] and torch.cuda.is_available():torch.cuda.set_rng_state_all(state['cuda'])
def verify_data(root):
    m=json.loads((root/'manifest.json').read_text(encoding='utf8'));assert not m['partial']
    for r in m['records']:
        p=(root/r['file']).resolve();assert p.is_relative_to(root.resolve()) and digest(p)==r['sha256'],r['id']
        assert r['geometry'].split('/')[0] in m['split'][r['split']]
    return digest(root/'manifest.json')
class LocalLogger:
    def __init__(self,path):self.path=Path(path)
    def report_scalar(self,title,series,value,iteration):
        with self.path.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(group=title,metric=series,value=float(value),epoch=int(iteration)),allow_nan=False)+'\n')
    def flush(self):pass
class LocalRun:
    def __init__(self,out):self.logger=LocalLogger(out/'metrics.jsonl')
    def get_logger(self):return self.logger
def make_task(cfg,out):return LocalRun(out),None
def log(logger,title,metrics,step):
    if logger:
        for k,v in metrics.items():
            if v is not None:logger.report_scalar(title,k,float(v),iteration=step)

def make_optimizer(model,cfg):
    assert cfg['optimizer']=='SOAP'
    return SOAP(model.parameters(),lr=cfg['lr'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'],precondition_frequency=cfg['precondition_frequency'])

def train_epoch(model,opt,trainset,cfg,rng,device):
    averages={};total_value=0.;last_norm=0.;steps=0
    for indices in epoch_batches(len(trainset.rows),cfg,rng):
        opt.zero_grad(set_to_none=True)
        for offset in range(0,len(indices),cfg['micro_batch']):
            micro=indices[offset:offset+cfg['micro_batch']]
            batch=[sample_case(trainset.load(trainset.rows[int(i)]),cfg,rng) for i in micro]
            loss,terms=loss_parts(model,stack(batch,device),cfg);assert torch.isfinite(loss)
            # A final short effective batch still has a case-mean gradient.
            (loss*(len(micro)/len(indices))).backward()
            weight=len(micro)/len(trainset.rows)
            total_value+=float(loss.detach())*weight
            for k,v in terms.items():averages[k]=averages.get(k,0.)+float(v.detach())*weight
        last_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'],error_if_nonfinite=True))
        opt.step();steps+=1
    return total_value,averages,last_norm,steps

def train(args,cfg):
    torch.set_num_threads(2);device=torch.device(args.device)
    if device.type=='cuda':assert torch.cuda.is_available()
    target=cfg['max_epochs'];assert isinstance(target,int) and target>0
    lr_at(target,cfg) # Validate the entire requested schedule before any task creation.
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if not args.resume:assert not (out/'history.jsonl').exists(),'Existing run: use --resume with latest checkpoint'
    data_sha=verify_data(args.data);trainset=CaseStore(args.data,'train');valset=CaseStore(args.data,'val')
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
    model=CFDModel(**cfg['architecture']).to(device);opt=make_optimizer(model,cfg)
    start=0;best=float('inf');best_epoch=0;history=[];optimizer_steps=0
    # Extending the endpoint does not change the scientific recipe or LR clock.
    recipe={k:v for k,v in cfg.items() if k not in ('max_epochs','clearml','name','project','output_uri')}
    cfg_sha=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    if args.resume:
        state=torch.load(args.resume,map_location='cpu',weights_only=False)
        assert state['format_version']==2 and state['manifest_sha256']==data_sha and state['config_sha256']==cfg_sha
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);start=state['epoch'];best=state['best'];best_epoch=state['best_epoch'];history=state['history'];optimizer_steps=state['optimizer_steps'];restore_rng(state['rng'],rng)
        assert state['scheduler']==dict(completed_epochs=start,next_lr=lr_at(start,cfg))
        assert start<target
        if best_epoch>0:
            best_path=args.resume.parent/'best.pt'
            assert best_path.is_file(), 'Keep the validation-selected best.pt alongside the resume checkpoint'
            prior_best=torch.load(best_path,map_location='cpu',weights_only=False)
            assert prior_best['epoch']==best_epoch and prior_best['manifest_sha256']==data_sha and prior_best['config_sha256']==cfg_sha
            if best_path.resolve()!=(out/'best.pt').resolve():shutil.copy2(best_path,out/'best.pt')
            del prior_best
        (out/'history.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in history),encoding='utf8')
    atomic_json(out/'config.json',cfg);atomic_json(out/'data_reference.json',dict(manifest=str(args.data/'manifest.json'),sha256=data_sha,qa_policy=trainset.manifest['qa_policy'],publication_ready=False))
    task,uploads=make_task(cfg,out);logger=task.get_logger() if task else None
    if uploads:uploads.add('config',out/'config.json');uploads.add('data_manifest',args.data/'manifest.json')
    def checkpoint(epoch,name):
        path=out/name;save(path,dict(format_version=2,model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,optimizer_steps=optimizer_steps,scheduler=dict(completed_epochs=epoch,next_lr=lr_at(epoch,cfg)),best=best,best_epoch=best_epoch,history=history,rng=rng_state(rng),config=cfg,config_sha256=cfg_sha,manifest_sha256=data_sha))
        if uploads:uploads.add({'initial.pt':'initial_state','best.pt':'best','final.pt':'final_state'}.get(name,'resume_state'),path)
        return path
    if start==0:checkpoint(0,'initial.pt')
    ml.resume_observations(model,args.data,cfg,device,logger,out,start,history,args.resume,uploads)
    model.train();beg=time.perf_counter();last=start
    try:
        for epoch in range(start+1,target+1):
            lr=lr_at(epoch-1,cfg)
            for group in opt.param_groups:group['lr']=lr
            total_value,averages,norm,steps=train_epoch(model,opt,trainset,cfg,rng,device)
            optimizer_steps+=steps;last=epoch
            if epoch==start+1 and logger:logger.report_scalar('Resume','verified_epoch',epoch,iteration=epoch)
            row=dict(epoch=epoch,optimizer_steps=optimizer_steps,cases=len(trainset.rows),loss=total_value,lr=lr,grad_norm=norm,terms=averages,seconds=time.perf_counter()-beg);history.append(row)
            with (out/'history.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
            ml.log_epoch(logger,row)
            log(logger,'train',dict(loss=total_value,lr=lr,optimizer_steps=optimizer_steps,**averages),epoch);print('EPOCH',epoch,'LOSS',total_value,'LR',lr,flush=True)
            if epoch%cfg['eval_every']==0 or epoch==target:
                result=evaluate(model,valset,cfg,device);score=result['summary']['selection_score'];assert math.isfinite(score)
                atomic_json(out/f'val_{epoch:06d}.json',result);log(logger,'val',result['summary'],epoch)
                valrow=dict(epoch=epoch,type='validation',summary=result['summary']);history.append(valrow)
                with (out/'history.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(valrow)+'\n')
                if uploads:uploads.add('validation_latest',out/f'val_{epoch:06d}.json')
                if score<best*(1-cfg['improvement_relative']):
                    best=score;best_epoch=epoch;checkpoint(epoch,'best.pt')
                    if uploads:uploads.add('validation_best',out/f'val_{epoch:06d}.json')
                ml.observe(model,args.data,cfg,device,logger,out,epoch,result,uploads)
                model.train()
                print('VALIDATION',epoch,score,'BEST',best_epoch,flush=True)
            if epoch%cfg['checkpoint_every']==0 or epoch==target:
                path=checkpoint(epoch,f'checkpoint_{epoch:06d}.pt');atomic_json(out/'latest.json',dict(epoch=epoch,path=path.name,best_epoch=best_epoch))
                for old in sorted(out.glob('checkpoint_*.pt'))[:-2]:old.unlink()
        checkpoint(last,'final.pt');atomic_json(out/'finished.json',dict(epoch=last,optimizer_steps=optimizer_steps,best_epoch=best_epoch,best_validation=best,reason='budget',test_evaluated=False))
        if uploads:uploads.add('history',out/'history.jsonl');uploads.add('finished',out/'finished.json')
    finally:
        if uploads:uploads.close()
        if task:task.get_logger().flush()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,default=HERE/'config.json');ap.add_argument('--data',type=Path,default=HERE/'prepared');ap.add_argument('--out',type=Path,default=HERE/'training');ap.add_argument('--device',default='cuda');ap.add_argument('--resume',type=Path);ap.add_argument('--train6',type=Path);ap.add_argument('--test-checkpoint',type=Path);ap.add_argument('--until-epoch',type=int);a=ap.parse_args()
    cfg=json.loads(a.config.read_text(encoding='utf-8-sig'))
    if a.until_epoch is not None:cfg['max_epochs']=a.until_epoch
    ml.TRAIN6_ROOT=a.train6
    if a.test_checkpoint:
        state=torch.load(a.test_checkpoint,map_location='cpu',weights_only=False);verified=verify_data(a.data)
        # The publication copy omits machine-specific source paths. Only this
        # exact pair of manifests has the same 242 verified case payloads.
        if state['manifest_sha256'] != verified:
            if (state['manifest_sha256'], verified) != (
                '413f99e4c25290ce7e2546d148bec6fc9fc20d4c1ac77dd4013948281e3a8fcd',
                '0afaf426897299983eb128d677f64b4db433bf1e344c9bdb480bc2b6614c306f',
            ):
                raise ValueError('The validation-selected checkpoint and CFD data do not match.')
        assert state['epoch']==state['best_epoch'],'Final test must use validation-selected best checkpoint'
        cfg=state['config'];model=CFDModel(**cfg['architecture']).to(a.device);model.load_state_dict(state['model'])
        a.out.mkdir(parents=True,exist_ok=True);dest=a.out/'test_final.json';assert not dest.exists(),'Test already evaluated: do not repeatedly select on test'
        atomic_json(dest,evaluate(model,CaseStore(a.data,'test'),cfg,a.device,all_points=True));print('TEST_REPORT',dest)
    else:train(a,cfg)
if __name__=='__main__':main()
