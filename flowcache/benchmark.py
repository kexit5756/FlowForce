"""Paired CPU measurement. Run from repo root: python -m flowcache.benchmark."""
import argparse
import csv
import platform
import statistics
import time
from pathlib import Path

import torch
import yaml

from nets.flow import build_model
from train import generate_pressure
from .sample import sample_many

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'emg':'IMF_EMG', 'emg_angles':'IMF_EMGAngles', 'emg_3d':'IMF_EMG3D'}
TASKS = [(1,1),(8,1),(100,1),(1,10),(8,4),(8,10)]  # draws, steps


def load(mode):
    args = argparse.Namespace(**yaml.safe_load((ROOT/'configs'/f'{mode}.yaml').read_text()))
    model = build_model(args,args.cond_mode)
    path = ROOT/'work_dir'/('iMF_'+mode)/(MODELS[mode]+'.pth')
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['ema_state_dict'],strict=True)
    return model.eval(),args


def signal(mode,seed,batch=1):
    rng = torch.Generator().manual_seed(seed)
    emg = torch.randn(batch,8,1248,generator=rng)*.02
    if mode=='emg':
        return emg
    pose = torch.randn(batch,20,1248,generator=rng)*.15
    return torch.cat([emg,pose],dim=1)


def reference(model,x,args,draws,steps):
    return torch.stack([generate_pressure(model,x,args,K=steps) for _ in range(draws)])


def invoke(fn,seed):
    torch.manual_seed(seed)
    start = time.perf_counter_ns()
    y = fn()
    ms = (time.perf_counter_ns()-start)/1e6
    return y, ms, torch.get_rng_state()


@torch.inference_mode()
def evaluate(mode,repeats,folder):
    model,args = load(mode)
    print(f'{mode}: strict EMA OK, parameters={sum(p.numel() for p in model.parameters())}')
    rows=[]
    for draws,steps in TASKS:
        x=signal(mode,90)
        methods=[lambda:reference(model,x,args,draws,steps),lambda:sample_many(model,x,draws,steps)]
        counts=[]
        # Check real encoder hits during warm-up only. Remove hook before measuring.
        for fn in methods:
            calls=[]
            hook=model.backbone.emg_encoder.register_forward_hook(lambda *_: calls.append(1))
            try: invoke(fn,999)
            finally: hook.remove()
            counts.append(len(calls))
        assert counts==[draws*steps,1],counts
        trials=[]
        for j in range(repeats):
            x=signal(mode,200+j)
            measured={}
            for idx in ((0,1) if j%2==0 else (1,0)):
                measured[idx]=invoke(methods[idx],1000+j)
            a,ma,ra=measured[0]
            b,mb,rb=measured[1]
            assert a.shape==b.shape==(draws,1,9,32)
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            delta=(a-b).abs().max().item()
            assert torch.equal(ra,rb) and torch.equal(a,b),(mode,draws,steps,j,delta)
            trials.append(dict(model=mode,draws=draws,steps=steps,input_seed=200+j,
                noise_seed=1000+j,first='reference' if j%2==0 else 'cached',
                baseline_calls=counts[0],cached_calls=counts[1],baseline_ms=ma,cached_ms=mb,
                max_abs=delta,rng_equal=True,elements=a.numel()))
            if j==0 and mode=='emg' and draws==100 and steps==1:
                with (folder/'samples.csv').open('w',newline='') as f:
                    w=csv.writer(f,lineterminator='\n')
                    w.writerow(['draw','region','frame','reference','cached'])
                    for draw in range(draws):
                        for region in range(9):
                            w.writerow([draw,region,31,a[draw,0,region,-1].item(),b[draw,0,region,-1].item()])
        rows+=trials
        ma,mb=[statistics.median(t[key] for t in trials) for key in ['baseline_ms','cached_ms']]
        print(f'  S={draws:3} K={steps:2}    {ma:9.3f} -> {mb:9.3f} ms   {ma/mb:5.2f}x   max_abs=0')
    return rows


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=ROOT/'course/runs/cache')
    cli.add_argument('--repeats',type=int,default=10)
    cli.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS))
    opts=cli.parse_args()
    if opts.repeats<1:cli.error('repeats must be positive')
    opts.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    print(f'CPU {platform.machine()} | {platform.system()} {platform.release()} | Python {platform.python_version()} | PyTorch {torch.__version__}')
    print(f'Synthetic inputs | batch 1 | 2 threads | {opts.repeats} paired runs | median time per S draws')
    rows=[]
    for mode in opts.models:
        rows.extend(evaluate(mode,opts.repeats,opts.out))
    with (opts.out/'timing.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(f"PASS {len(rows)} pairs, {sum(r['elements'] for r in rows)} scalar comparisons, identical RNG state")

if __name__=='__main__':
    main()
