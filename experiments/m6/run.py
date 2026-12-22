"""M6 single B200 convergence suite. Run from p4-pretrain. Use --resume DIRECTORY to retry incomplete arms."""
import argparse
import os
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
import numpy as np

ROOT = Path(os.environ.get('P4_M6_DATA', '.')).resolve()
REV = '759f9c05e6e10741ef3fb5fabd0653e333f91512'
HASHES = {
    'train': 'f167bdc2895573d4a8dd95c69b324978231742f5a520a3b1f56822a1c18c3799',
    'val': 'c1f5317b40a0d16f592872586dbab102fe00da9b6ea64973dfba58417cb68973',
}
def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)

def plan(n, length, batch, steps, seed):
    available=(n-1)//length
    require(0 < batch*steps <= available,'Not enough complete training blocks')
    ids=np.random.default_rng(seed).permutation(available)[:batch*steps].astype('<i8')
    require(np.unique(ids).size==ids.size,'Repeated training blocks')
    return ids.reshape(steps,batch)

def fetch(data, ids, length):
    indexes=ids[:,None]*length+np.arange(length+1)
    return data[indexes].astype(np.int64)

def data_test():
    x=np.arange(1025,dtype='<u2')
    ids=plan(len(x),16,4,16,42)
    assert np.array_equal(ids,plan(len(x),16,4,16,42))
    a=fetch(x,ids.ravel(),16)
    assert np.array_equal(a[:,1:],a[:,:-1]+1)
    assert np.array_equal(np.sort(a[:,1:].ravel()),x[1:])
    try:
        plan(len(x),16,4,17,42)
    except ValueError:
        pass
    else:
        raise AssertionError('Excess batch accepted')
    full=plan(66880752,1024,16,4000,1337)
    assert full.size==64000 and int(full.max()+1)*1024<66880752
    print('PASS sampler: reproducibility, shifts, target uniqueness, bounds, 4000-step plan')

def train(arm, out, *, diagnostic=None, probe_factory=None):
    args=argparse.Namespace(mode='fp8' if arm in ('fp8-calibrated', 'fp8-replay') else arm,
                            data=ROOT,seed=SEED,smoke=diagnostic is not None,
                            prediction=diagnostic or PRED)
    data_test()
    gpu=args.mode!='cpu'
    smoke=args.smoke or not gpu
    require(smoke or args.prediction.strip(),'Provide a pre-run prediction')
    repo=Path.cwd()
    git=['git','-c',f'safe.directory={repo}']
    rev=subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()
    require(rev==REV,'Unexpected checkout')
    files=['model.py','model_configs.py','bench.py','train.py','m6_precision.py']
    require(not subprocess.check_output(git+['status','--porcelain','--',*files]),'Modified P4 dependencies')
    sys.path.insert(0,str(repo))
    import torch
    from model import GPT
    from model_configs import MODELS, DEBUG_MODELS
    from train import build_optimizer, lr_at

    if gpu:
        require(torch.cuda.is_available(),'CUDA unavailable')
        from torch.nn.attention import SDPBackend, sdpa_kernel
        torch.set_float32_matmul_precision('high')
    else:
        torch.set_num_threads(4)
    device='cuda' if gpu else 'cpu'
    cfg=MODELS['gpt-125m'] if gpu else DEBUG_MODELS['gpt-tiny']
    T=cfg.block_size
    B=16 if gpu else 2
    steps=4000 if not smoke else 10
    interval=250 if not smoke else 5
    log_every=10 if not smoke else 1
    warmup = 2 if diagnostic == 'smoke' else 200
    tokens={}
    for name,h in HASHES.items():
        p=args.data/'tokens'/(name+'.bin')
        require(digest(p)==h,'Checksum mismatch: '+name)
        tokens[name]=np.memmap(p,mode='r',dtype='<u2')
    ids=plan(len(tokens['train']),T,B,steps,args.seed)
    nv=(len(tokens['val'])-1)//T
    if smoke:
        nv=min(nv,2*B+1)
    require(nv>0,'No validation data')
    print('Results',out,flush=True)
    torch.manual_seed(args.seed)
    model=GPT(cfg).to(device)
    def weight_hash(net):
        h=hashlib.sha256()
        for name,p in sorted(net.named_parameters()):
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    initial=weight_hash(model)
    te=recipe=None
    if args.mode in ('te-bf16','fp8','nvfp4'):
        import transformer_engine.pytorch as te
        from m6_precision import convert_internal_linears
        require(convert_internal_linears(model)==4*cfg.n_layer,'Conversion count')
        require(weight_hash(model)==initial,'Conversion changed initialization')
        if args.mode=='fp8':
            from transformer_engine.common.recipe import DelayedScaling, Format
            recipe=DelayedScaling(fp8_format=Format.HYBRID,amax_history_len=16)
        elif args.mode=='nvfp4':
            from transformer_engine.common.recipe import NVFP4BlockScaling
            recipe=NVFP4BlockScaling()
    require(model.lm_head.weight is model.transformer.wte.weight,'Lost weight tying')
    evaluator=GPT(cfg).to(device).eval().requires_grad_(False)
    opt=build_optimizer(model,6e-4,0.1,device)
    torch.manual_seed(args.seed)
    from importlib.metadata import version
    require(T==1024 and nv==(33 if smoke else 1370) and 'B200' in torch.cuda.get_device_name(0),'Unexpected workload or hardware')
    require(version('transformer-engine')=='2.19.0' and str(torch.__version__)=='2.8.0+cu128','Environment changed')
    config=dict(arm=arm,te_version=version('transformer-engine'),cuda=torch.version.cuda,
                numpy=np.__version__,recipe=str(recipe),mode=args.mode,smoke=smoke,model=cfg.name,seed=args.seed,steps=steps,
                batch=B,length=T,val_blocks=nv,val_interval=interval,warmup=warmup,
                lr=6e-4,weight_decay=0.1,clip=1.0,initial_sha256=initial,
                order_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                data=HASHES,git=rev,runner_sha256=digest(__file__),torch=torch.__version__,
                device=torch.cuda.get_device_name(0) if gpu else 'cpu',
                validation='native BF16 Flash' if gpu else 'native FP32 CPU',
                prediction=args.prediction)
    write(out/'config.json',config)
    print(json.dumps(config),flush=True)

    @contextmanager
    def precision(training):
        with (torch.autocast('cuda',dtype=torch.bfloat16) if gpu else nullcontext()), \
             (sdpa_kernel(SDPBackend.FLASH_ATTENTION) if gpu else nullcontext()):
            if training and te is not None:
                with te.autocast(enabled=recipe is not None,recipe=recipe,amax_reduction_group=None):
                    yield
            else:
                yield

    def batch(split,indices):
        z=torch.from_numpy(fetch(tokens[split],indices,T)).to(device)
        return z[:,:-1].contiguous(),z[:,1:].contiguous()

    def sync():
        if gpu:
            torch.cuda.synchronize()

    @torch.no_grad()
    def evaluate():
        src=dict(model.named_parameters())
        dst=dict(evaluator.named_parameters())
        require(src.keys()==dst.keys(),'Evaluator parameters differ')
        for k,p in dst.items():
            p.copy_(src[k])
        total=torch.zeros((),device=device,dtype=torch.float64)
        with precision(False):
            for i in range(0,nv,B):
                indexes=np.arange(i,min(i+B,nv))
                x,y=batch('val',indexes)
                loss=evaluator(x,y)[1]
                total.add_(loss.double()*len(indexes))
        result=total.item()/nv
        require(math.isfinite(result),'Nonfinite validation loss')
        return result

    def log(row):
        s=json.dumps(row,allow_nan=False)
        with (out/'metrics.jsonl').open('a') as f:
            f.write(s+'\n')
        print(s,flush=True)

    probe = probe_factory(model, args.mode, out) if diagnostic else None
    model.train()
    start=time.perf_counter()
    train_s=0.0
    def validate(step):
        before=time.perf_counter()
        loss=evaluate()
        log(dict(event='val',step=step,tokens=step*B*T,val_loss=loss,ppl=math.exp(loss),
                 val_tokens=nv*T,eval_s=time.perf_counter()-before,train_s=train_s,
                 wall_s=time.perf_counter()-start))
        return loss
    first=validate(0)
    if smoke:
        require(abs(first-evaluate())<1e-5,'Validation unstable')
    elapsed=0.0
    if arm=="fp8-calibrated":
        require(args.mode=="fp8" and not opt.state,"Invalid calibration setup")
        sync()
        tic=time.perf_counter()
        x0,y0=batch("train",ids[0])
        opt.zero_grad(set_to_none=True)
        with precision(True):
            bootstrap=model(x0,y0)[1]
        require(torch.isfinite(bootstrap).item(),"Nonfinite calibration loss")
        bootstrap.backward()
        sync()
        elapsed=time.perf_counter()-tic
        if probe:
            probe.measure("discarded")
        opt.zero_grad(set_to_none=True)
        del x0,y0,bootstrap
        require(not opt.state and weight_hash(model)==initial,"Calibration changed weights or optimizer")
        require(all(p.grad is None for p in model.parameters()),"Residual gradients")
        log(dict(event="calibration",extra_tokens=B*T,seconds=elapsed,optimizer_steps=0))
    for base in range(0,steps,log_every):
        sync()
        tic=time.perf_counter()
        losses=[]
        norms=[]
        for j in range(base,base+log_every):
            lr=lr_at(j,6e-4,warmup,3999 if diagnostic=='calibration' else steps-1)
            for group in opt.param_groups:
                group['lr']=lr
            opt.zero_grad(set_to_none=True)
            x,y=batch('train',ids[j])
            with precision(True):
                loss=model(x,y)[1]
            require(torch.isfinite(loss).item(),f'Nonfinite loss at update {j+1}')
            loss.backward()
            if probe and j == 0:
                probe.measure("gradient")
                if arm == "fp8-replay":
                    opt.zero_grad(set_to_none=True)
                    with precision(True):
                        repeat = model(x,y)[1]
                    repeat.backward()
                    probe.measure("repeat")
                    require(not opt.state and weight_hash(model)==initial, "Replay updated state")
                    print("FROZEN_REPLAY_PASS", flush=True)
                    return
                probe.snapshot()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            if probe and j == 0:
                probe.measure("update")
            losses.append(loss.detach())
            norms.append(norm.detach())
        sync()
        dt=time.perf_counter()-tic
        train_s+=dt
        step=base+log_every
        log(dict(event='train',step=step,tokens=step*B*T,lr=lr,
                 mean_loss=torch.stack(losses).mean().item(),
                 mean_raw_grad_norm=torch.stack(norms).float().mean().item(),
                 norms_above_clip=int((torch.stack(norms)>1.0).sum().item()),
                 max_raw_grad_norm=torch.stack(norms).max().item(),
                 tokens_s=B*T*log_every/dt,train_s=train_s))
        if step%interval==0:
            final=validate(step)
    through_val=time.perf_counter()-start
    require(all(torch.isfinite(p).all().item() for p in model.parameters()),'Nonfinite parameters')
    last=weight_hash(model)
    require(last!=initial,'Weights unchanged')
    summary=dict(arm=arm,calibration_s=elapsed,extra_tokens=B*T if arm=='fp8-calibrated' else 0,
                 wall_through_final_validation_s=through_val,
                 steps=steps,tokens=steps*B*T,initial_val_loss=first,final_val_loss=final,
                 final_weight_sha256=last,train_s=train_s,train_tokens_s=steps*B*T/train_s,
                 peak_bytes_including_evaluator=torch.cuda.max_memory_allocated() if gpu else None)
    write(out/'summary.json',summary)
    print('PASS',json.dumps(summary),flush=True)

import fcntl
import shutil
import tarfile
from datetime import datetime, timezone

PRED = 'Replication of all nine M6 runs at the measured revision.'
HOME=Path(os.environ.get('P4_M6_OUTPUT', '.')).resolve()

def read(p):
    return json.loads(p.read_text())

def verify(folder,arm,ref):
    cfg=read(folder/'config.json')
    summary=read(folder/'summary.json')
    rows=[json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
    val=[r for r in rows if r['event']=='val']
    tr=[r for r in rows if r['event']=='train']
    cal=[r for r in rows if r['event']=='calibration']
    require(cfg['arm']==summary['arm']==arm and cfg['runner_sha256']==digest(__file__),'Runner or arm mismatch')
    require([r['step'] for r in val]==list(range(0,4001,250)) and
            all(r['val_tokens']==1402880 and math.isfinite(r['val_loss']) for r in val),'Validation schedule')
    require([r['step'] for r in tr]==list(range(10,4001,10)) and
            summary['tokens']==65536000 and summary['steps']==4000 and
            val[-1]['val_loss']==summary['final_val_loss'],'Incomplete training')
    require(len(cal)==int(arm=='fp8-calibrated') and
            all(r['extra_tokens']==16384 and r['optimizer_steps']==0 for r in cal),'Calibration count')
    if ref:
        common,initial=ref
        for key in cfg:
            if key not in ('arm','mode','recipe'):
                require(cfg[key]==common[key],'Mismatch: '+key)
        require(abs(val[0]['val_loss']-initial)<1e-5,'Initial validation mismatch')
    summary['fraction_above_clip']=sum(r['norms_above_clip'] for r in tr)/4000
    summary['val250']=val[1]['val_loss']
    return (cfg,val[0]['val_loss']),summary

def suite(root):
    print('Results',root,flush=True)
    print('Running seed',SEED,flush=True)
    planfile=root/'protocol.json'
    if not planfile.exists():
        shutil.copyfile(__file__,root/'run.py')
        write(planfile,dict(created_utc=datetime.now(timezone.utc).isoformat(),prediction=PRED,
              arms=ARMS,runner=digest(__file__),git=REV,seed=SEED,steps=4000,data=HASHES))
    require(read(planfile)['runner']==digest(__file__)==digest(root/'run.py'),'Use original saved runner')
    print(PRED,flush=True)
    ref=None
    results={}
    for arm in ARMS:
        dest=root/arm
        if not dest.exists():
            tmp=Path(tempfile.mkdtemp(prefix=arm+'-attempt-',dir=root))
            print('Starting',arm,tmp,flush=True)
            with (tmp/'run.log').open('w') as log:
                proc=subprocess.Popen([sys.executable,'-B','-u',str(root/'run.py'),'--child',arm,str(tmp),str(SEED)],
                                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if not line.startswith('{"event": "train"'):
                        print(line,end='',flush=True)
                require(proc.wait()==0,'Failed '+arm+' see '+str(tmp/'run.log'))
            verify(tmp,arm,ref)
            tmp.rename(dest)
        current,results[arm]=verify(dest,arm,ref)
        if ref is None:
            ref=current
        print('Verified',arm,results[arm]['final_val_loss'],flush=True)
    delta=results['fp8-calibrated']['final_val_loss']-results['fp8']['final_val_loss']
    write(root/'comparison.json',dict(results=results,calibrated_minus_default=delta))
    path=root.with_name(root.name+'.tar.gz')
    with tarfile.open(path,'w:gz') as archive:
        for name in ['protocol.json','run.py','comparison.json',*ARMS]:
            archive.add(root/name,arcname=root.name+'/'+name)
    with tarfile.open(path) as archive:
        for member in archive:
            if member.isfile():
                require(archive.extractfile(member).read()==(root.parent/member.name).read_bytes(),'Archive mismatch')
    print('PASS calibrated minus default FP8 final loss',delta)
    print('Archive SHA256',digest(path))
    print('Archive', path)


def setup(seed):
    global SEED,ARMS,PRED
    require(seed in (1337,42,2026),'Unexpected seed')
    SEED=seed
    ARMS=['fp8','fp8-calibrated']
    if SEED==1337:
        ARMS=['te-bf16','fp8','fp8-calibrated','bf16','nvfp4']
        PRED='Replication of the initial five-arm protocol. Compare absolute FP8 difference with 0.02.'
    else:
        PRED='Replication of the two follow-up pairs. Report signed final loss differences.'
    if SEED==42:
        ARMS.reverse()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--test-data-only',action='store_true')
    parser.add_argument('--child',nargs=3,help=argparse.SUPPRESS)
    a=parser.parse_args()
    if a.test_data_only:
        data_test()
    elif a.child:
        arm,folder,seed=a.child
        setup(int(seed))
        require(arm in ARMS and set(Path(folder).iterdir())=={Path(folder)/'run.log'},'Invalid child run')
        train(arm,Path(folder))
    else:
        require(os.getenv('P4_M6_DATA') and os.getenv('P4_M6_OUTPUT'), 'Set P4_M6_DATA and P4_M6_OUTPUT')
        HOME.mkdir(parents=True,exist_ok=True)
        with (HOME/'full.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            base=a.resume.resolve() if a.resume else Path(tempfile.mkdtemp(prefix='repeats-',dir=HOME))
            if not a.resume:
                shutil.copyfile(__file__,base/'run.py')
                write(base/'plan.json',dict(seeds=[1337,42,2026],prediction=PRED,runner=digest(__file__)))
            require(read(base/'plan.json')['runner']==digest(__file__)==digest(base/'run.py'),'Runner mismatch')
            print('Resume:',sys.executable,'-B -u',base/'run.py','--resume',base,flush=True)
            deltas=[]
            for seed in [1337,42,2026]:
                setup(seed)
                d=base/f'seed-{seed}'
                d.mkdir(exist_ok=True)
                suite(d)
                require(all(read(d/arm/'config.json')['seed']==seed for arm in ARMS),'Seed mismatch')
                deltas.append(read(d/'comparison.json')['calibrated_minus_default'])
            print('Paired differences',deltas,'Follow-up mean',sum(deltas[1:])/2)
