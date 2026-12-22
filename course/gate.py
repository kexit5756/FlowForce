"""Second experiment, new random seeds. Distinguish sudden artifacts from clean changes."""
from probe import torch, load, predict, candidates, decide

def gated(old,proposals,current,threshold=2.0):
    # Never compare absolute amplitudes across electrodes. Compare each with its own history.
    power=current.square()
    ratio=(power[:,:,-256:].mean(2)/(power[:,:,:-256].mean(2)+1e-10)).sqrt()
    allow=ratio>threshold
    difference=(old[:,None,:,8:]-proposals[:,:,:,:24]).abs().mean((2,3))
    eligible=difference[:,1:].masked_fill(~allow,float('inf'))
    best,index=eligible.min(1)
    return torch.where(best<.95*difference[:,0],index+1,0),ratio

@torch.no_grad()
def run(model,seed,n=32):
    torch.manual_seed(seed)
    x=torch.randn(n,8,1504)*(.004+.036*torch.rand(n,8,1))
    row=torch.arange(n)
    ch=torch.randperm(n)%8
    z=torch.randn(n,9,40)
    old=predict(model,x[:,:,:1248],z[:,:,:32])
    now=z[:,:,8:].repeat_interleave(9,0)
    for kind in ('clean','strong','weak','onset','onset+fault'):
        clean=x[:,:,256:].clone()
        if kind.startswith('onset'):clean[:,:,-256:]*=3
        cur=clean.clone()
        if kind in ('strong','weak','onset+fault'):
            cur[row,ch,-256:]+=torch.randn(n,256)*(.03 if kind=='weak' else .15)
        ref=predict(model,clean,z[:,:,8:])
        y=predict(model,candidates(cur),now).view(n,9,9,32)
        ids,ratio=gated(old,y,cur)
        peak=ratio.max(1)
        own=torch.where(peak.values>2,peak.indices+1,0)
        rms=cur[:,:,-256:].square().mean(2).argmax(1)+1
        # Compare the same nine outputs for every selection policy.
        def error(idx):return (y[row,idx,:,-8:]-ref[:,:,-8:]).abs().mean((1,2))
        yield torch.stack([error(0),error(rms),error(own),error(decide(old,y)),error(ids),(ids!=0).float()],1)

if __name__=='__main__':
    torch.set_num_threads(2)
    model,_=load()
    all_runs=torch.cat([torch.stack(list(run(model,i))) for i in (41,42,43,44)],1)
    print('Follow-up | synthetic only | seeds 41-44 | 128 pairs per condition')
    print('Deviation from clean predictions, normalized units. Last column = action rate.')
    print('Condition         Keep   Max RMS  Ratio only    Paired    Gated     Rate')
    for k,r in zip(['clean','strong','weak','onset','onset+fault'],all_runs.mean(1)):
        print(f'{k:14s}'+''.join(f'{v.item():10.6f}' for v in r))
