from p4615_base import *
arms=['base','fullKO','fullSelf','fullOtherQ','lastKO','lastSelf','same','wrong','alias','wrongAlias','avg','avgAlias']
@t.no_grad()
def run(rr,last,loc,x):
    for k,h in read(T/'locked.json')['hashes'].items():assert sha(ROOT/k)==h
    groups=read(T/'groups.json')
    keep=[i for i,r in enumerate(rr)if r['pair']>=12]
    write(s.out/'design.json',dict(ids=keep,arms=arms,lock=sha(T/'locked.json')))
    x=x[keep];loc=loc[keep];last=last[keep];rr=[rr[i]for i in keep]
    n=len(rr);N=len(arms);idx=t.arange(n,device='cuda')
    assert n==160
    for i,r in enumerate(rr):
        k=rr[(i+80)%n]
        assert (r['id'],r['form'])==(k['id'],k['form']) and r['q']!=k['q']
        assert r['ids'][r['start']:r['end']]==k['ids'][k['start']:k['end']]
        for j in range(4):
            b=rr[((i+80)%n)^j]
            assert b['pair']==r['pair'] and (b['id']!=r['id'])==bool(j&1) and (b['form']!=r['form'])==bool(j&2)
    cross=(idx+80)%n;start=t.tensor([r['start']for r in rr],device='cuda')
    end=t.tensor([r['end']for r in rr],device='cuda')-1
    pos=(t.arange(s.W,device='cuda')+start[cross,None]-start[:,None]).clamp(0,s.W-1)
    s.fwd(x,7);x=x[None].repeat(N,1,1,1)
    for j in range(8,14):
        sel=t.tensor(groups[str(j)]['candidate'],device='cuda')
        with s.layers(j)as ls:
            layer=ls[0];chunks=[]
            for z in x.view(-1,s.W,s.H).split(32):
                y,a=s.tapped(layer,z);z.copy_(y)
                chunks.append(a.index_select(-1,sel))
                del y,a
            u=t.cat(chunks).view(N,n,s.W,-1)
            down=layer.mlp.down_proj.weight.index_select(1,sel)
            for k,d in [(1,0),(2,u[0]),(3,u[0,cross[:,None],pos])]:
                x[k]+=F.linear((d-u[k])*(loc==1)[...,None],down)
            val=u[0,idx,end];same=val[cross];wrong=val[cross^1];alias=val[cross^2];bad=val[cross^3]
            for k,d in enumerate([0,val,same,wrong,alias,bad,(same+wrong)/2,(alias+bad)/2],4):
                x[k,idx,end]+=F.linear(d-u[k,idx,end],down)
        s.log('B'+str(j),5+3*(j-7))
    x=x.flatten(0,1)
    for j in range(14,40):
        s.fwd(x,j,48)
        if j%2:s.log('B'+str(j),24+3*(j-15))
    y=s.score(x,last.repeat(N)).view(N,2,20,4,11).cpu().numpy()
    b=np.load(T/'causal1/scores.npy')[:2,:,12:]
    err=[float(abs(y[k]-b[int(k==1)]).max())for k in [0,1,2,5]]
    np.save(s.out/'scores.npy',y);write(s.out/'check.json',dict(error=err))
    assert max(err)<.002 and np.isfinite(y).all(),err
if __name__=='__main__':launch(run)
