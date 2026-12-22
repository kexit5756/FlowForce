"""Independent synthetic challenge after observing the common-mode failure in gate.py."""
from probe import torch, load, predict, candidates
from gate import gated

def relative(old,options,ratio):
    # Cancel common gain. Only a local excess may trigger intervention.
    excess=ratio/ratio.median(1,keepdim=True).values.clamp_min(.01)
    d=(old[:,None,:,8:]-options[:,:,:,:24]).abs().mean((2,3))
    peak=excess.max(1)
    baseline=torch.where(peak.values>1.5,peak.indices+1,0)
    # Accept a pronounced isolated anomaly. For borderline excess require an overlap improvement.
    accept=(peak.values>=2) | (d.gather(1,(peak.indices+1)[:,None]).squeeze(1)<.95*d[:,0])
    return baseline,torch.where(accept,baseline,0)

@torch.no_grad()
def experiment(m,seed,n=32):
    torch.manual_seed(seed)
    x=torch.randn(n,8,1504)*(.004+.036*torch.rand(n,8,1))
    row=torch.arange(n)
    ch=torch.randperm(n)%8
    z=torch.randn(n,9,40)
    old=predict(m,x[:,:,:1248],z[:,:,:32])
    now=z[:,:,8:].repeat_interleave(9,0)
    for kind in ('clean','strong','weak','onset','onset+fault','local onset'):
        clean=x[:,:,256:].clone()
        if kind.startswith('onset'):clean[:,:,-256:]*=3
        if kind=='local onset':clean[row,ch,-256:]*=3
        cur=clean.clone()
        if kind in ('strong','weak','onset+fault'):
            cur[row,ch,-256:]+=torch.randn(n,256)*(.03 if kind=='weak' else .15)
        ref=predict(m,clean,z[:,:,8:])
        y=predict(m,candidates(cur),now).view(n,9,9,32)
        before,ratio=gated(old,y,cur)
        peak=ratio.max(1)
        own=torch.where(peak.values>2,peak.indices+1,0)
        base,proposed=relative(old,y,ratio)
        def error(ids):return (y[row,ids,:,-8:]-ref[:,:,-8:]).abs().mean((1,2))
        yield torch.stack([error(0),error(own),error(before),error(base),error(proposed),(proposed!=0).float()],1)

if __name__=='__main__':
    torch.set_num_threads(2)
    model,_=load()
    metrics=torch.cat([torch.stack(list(experiment(model,i))) for i in (61,62,63,64)],1)
    print('Synthetic challenge | seeds 61-64 | 128 pairs per condition')
    print('MAE relative to clean model output. Rate = fraction changed by final rule.')
    print('Condition         Keep     Ratio      Gate   Relative    Hybrid      Rate')
    for k,r in zip(['clean','strong','weak','onset','onset+fault','local onset'],metrics.mean(1)):
        print(f'{k:14s}'+''.join(f'{v.item():10.6f}' for v in r))
