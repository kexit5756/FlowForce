"""CPU smoke test and preregistered synthetic fault probe. No D1 scores here."""
import sys
from argparse import Namespace
from pathlib import Path
import platform
import torch
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nets.flow import build_model
from train import generate_pressure, sample_training_triplet, jvp_u

def load():
    args = Namespace(**yaml.safe_load((ROOT/'configs/emg.yaml').read_text()))
    model = build_model(args, args.cond_mode)
    checkpoint = torch.load(ROOT/'work_dir/iMF_emg/IMF_EMG.pth',map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['ema_state_dict'], strict=True)
    return model.eval(), args

def smoke(model,args):
    x=torch.randn(2,8,1248)*0.02
    with torch.no_grad():
        torch.manual_seed(1000)
        a=generate_pressure(model,x,args,1)
        torch.manual_seed(1000)
        eps=torch.randn_like(a)
        u,_=model(x,eps,torch.ones(2),torch.zeros(2))
        torch.testing.assert_close(a,eps-u)
        torch.manual_seed(1001)
        b=generate_pressure(model,x,args,1)
        assert a.shape==(2,9,32) and torch.isfinite(a).all() and not torch.equal(a,b)
        print('Eq.6  PASS   K=1 equals noise - u     output',tuple(a.shape))
        print(f'Seeds 1000 / 1001   mean absolute prediction difference = {(a-b).abs().mean():.6f}')
    f=torch.rand_like(a)
    z,v,t,r=sample_training_triplet(f)
    torch.testing.assert_close(z,f+t[:,None,None]*v)
    u,inst=model(x,z,t,r)
    du=jvp_u(model,x,z,t,r,inst.detach())
    loss=((u+(t-r)[:,None,None]*du.detach()-v)**2+(inst-v)**2).mean()
    loss.backward()
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().max()>0 for g in grads)
    print('Eq.1-5 PASS  interpolation / JVP / backward   finite gradient tensors:',len(grads))
    model.zero_grad(set_to_none=True)

def predict(model,x,noise):
    u,_=model(x,noise,torch.ones(len(x)),torch.zeros(len(x)))
    return noise-u

def decide(previous,proposals,margin=.05):
    # previous: B x 9 x 32. proposals: B x options x 9 x 32.
    # Compare only the 24 aligned output frames. Use neither new-frame targets nor clean input.
    mismatch=(previous[:,None,:,8:]-proposals[:,:,:,:24]).abs().mean((2,3))
    best=mismatch.argmin(1)
    accept=mismatch.min(1).values < (1-margin)*mismatch[:,0]
    return torch.where(accept,best,0)

def candidates(x):
    # At most one localized transient in the new raw tail. Alternative 0 leaves all signals intact.
    options=x[:,None].repeat(1,9,1,1)
    for j in range(8):
        options[:,j+1,j,-256:]=(x[:,(j-1)%8,-256:]+x[:,(j+1)%8,-256:])/2
    return options.flatten(0,1)

@torch.no_grad()
def trial(model,seed,n=32):
    torch.manual_seed(seed)
    # Two adjacent windows spanning 40 STFT frames, with 24 predictions in common.
    s=torch.randn(n,8,1504)*torch.rand(n,8,1)*.04
    prev=s[:,:,:1248]
    clean=s[:,:,256:]
    bad=clean.clone()
    row=torch.arange(n)
    channel=row%8
    bad[row,channel,-256:]+=.15*torch.randn(n,256)
    noise=torch.randn(n,9,40)
    old=predict(model,prev,noise[:,:,:32])
    now=noise[:,:,8:]
    ref=predict(model,clean,now)
    paired=now.repeat_interleave(9,0)
    opts=candidates(bad)
    y=predict(model,opts,paired).view(n,9,9,32)
    noisy=predict(model,opts,torch.randn_like(paired)).view_as(y)
    yes=decide(old,y)
    other=decide(old,noisy)
    # Control for sampling noise by scoring all selected indices on the same paired outputs.
    null=decide(old,predict(model,candidates(clean),paired).view_as(y))
    def dist(ids):
        return (y[row,ids,:,-8:]-ref[:,:,-8:]).abs().mean((1,2))
    rms=bad[:,:,-256:].square().mean(2).argmax(1)+1
    return torch.stack([dist(0),dist(yes),dist(other),dist(rms),
                        (yes==channel+1).float(),(yes!=0).float(),(null!=0).float()],1)

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(123)
    model,args=load()
    print('FlowForce | CPU | Python',platform.python_version(),'| torch',torch.__version__)
    print('IMF_EMG.pth   EMA strict load PASS   parameters:',sum(p.numel() for p in model.parameters()))
    print('Synthetic inputs only. No PiMForce labels or benchmark claims.')
    smoke(model,args)
    out=torch.cat([trial(model,s) for s in (21,22,23,24)])
    print('Fault probe: 128 pairs | 8 channels | 24 overlap + 8 new frames | margin 5%')
    print('Deviation from clean MODEL OUTPUT (lower is better, not force error)')
    for name,value in zip(['Unchanged','Paired noise','Independent noise','Max RMS replacement',
                            'Correct channel rate','Repair rate','Clean false repair rate'],out.mean(0)):
        print(f'{name:26} {value.item():.6f}')
    print('Per-seed paired minus unchanged:',[round(x.item(),6) for x in (out[:,1]-out[:,0]).view(4,32).mean(1)])
