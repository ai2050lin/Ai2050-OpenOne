"""Input-output factorization with the actual projected feedback operator."""
from p4585_base import *
modes=['SS','SE','ES','EE','RR','EEcross']
seeds=[4583,4585,4587]
def main(p,d):
    _,_,log=b.entry(d)
    a=loadpt('basis');e=t.load(R83/'axis1/local/basis.pt',weights_only=True,map_location='cuda')
    for x in ('x0','bias'):need(t.equal(a[x],e[x]),'same centering')
    path={'S':a['U'],'E':e['U']}
    vx={k:training(U)for k,U in path.items()}
    rr=jsonread(PA);sel=np.array([not x['train']for x in rr['plants']])
    pick=sel[np.nonzero(valid(rr['rows']))[0]//4]
    pos=np.load(FIT/'bias.npy');rv=un(references('v'))
    pos[10]=np.concatenate([rv[:,0],rv[:,0]-rv[:,1]],1).mean(0)
    prev=(.65**(t.arange(11,device='cuda')[:,None]-t.arange(11,device='cuda')-1)).tril(-1)
    def data(r,h,y,vv):
        v=t.tensor(valid(r),device='cuda');ow,part=t.where(v)
        target=t.cat([vv[:,0],vv[:,0]-vv[:,1]],1)
        base=t.tensor(pos,device='cuda')[part];base[part==0,1024:]=0
        return v,part,t.arange(len(part),device='cuda')-part,h,y,target,base
    def subset(n):return t.tensor(un(np.load(CA/(n+'.npy'))[pick]),device='cuda')
    data1=data(rows,full(ENTRY/'h8.npy'),full(TEST/'s12.npy'),full(TEST/'v.npy'))
    data2=data([r for i,r in enumerate(rr['rows'])if sel[i//4]],subset('h8'),subset('h14'),subset('v'))
    after=[gpu82('block'+str(i),'conditional')for i in range(12,24)]
    read=gpu82('read24','coef')
    log('bases',1,19)
    it=0
    for seed in seeds:
        t.manual_seed(seed+77)
        rot=t.linalg.qr(t.randn(256,256,device='cuda',dtype=t.float64)).Q.float()
        path['R']=path['E']@rot
        v,x,x0,bias,sd,acc=vx['E']
        vx['R']=(v,x@rot,x0,bias,sd,acc)
        for mode in modes:
            u,o=mode[:2];I,O=path[u],path[o]
            feedback=O.T@I if u!=o else None
            v,x,*_=vx[u];_,y,x0,bias,sd,acc=vx[o]
            def roll(first):
                ds=[];cum=t.zeros_like(first)
                for i in range(12):
                    dx=cum if feedback is None else cum@feedback
                    q=net(first+dx,slice(i,i+1))
                    ds.append(q);cum=cum+q*sd[i]
                return t.cat(ds)
            t.manual_seed(seed)
            t.set_float32_matmul_precision('high')
            net=History('cross' if mode.endswith('cross')else 'self')
            for joint in [False,True]:
                opt=t.optim.AdamW(net.parameters(),lr=.0008 if joint else .002,fused=True)
                for epoch in range(8):
                    rng=t.Generator(device='cuda').manual_seed(seed+epoch+8*joint)
                    for ids in t.randperm(len(v),device='cuda',generator=rng).split(192):
                        mask=v[ids][None,:,:,None];target=y[:,ids]
                        opt.zero_grad(set_to_none=True)
                        delta=roll(x[:1,ids]) if joint else net(x[:-1,ids],slice(None))
                        err=(delta-target.diff(dim=0)/sd).square()
                        if joint:err=err+(((delta*sd).cumsum(0)-(target[1:]-target[:1]))/acc).square()
                        loss=(err*mask).sum()/(mask.sum()*12*W)
                        loss.backward();t.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            t.set_float32_matmul_precision('highest')
            if seed==4583:t.save(net.state_dict(),d/f'{mode}.pt')
            with t.no_grad():
                for tag,(v0,part,ix,h,y14,tar,base)in enumerate((data1,data2)):
                    a0=padded((h-x0)@I,v0)[None]
                    pred=h+bias.sum(0)+((roll(a0)*sd).sum(0)[v0]@O.T)
                    he=sse(pred-y14)
                    for layer in after:pred=pred+layer[3]+features(pred,layer,v0,prev,ix)@layer[2]
                    zz=base+features(pred,read,v0,prev,ix)@read[2]
                    zz[part==0,1024:]=0
                    val=t.cat([he[:,None],sse((tar-zz).view(-1,2,1024))],1)
                    need(t.isfinite(val).all(),'finite')
                    np.save(d/f'{seed}_{mode}_{tag}.npy',val.cpu().numpy())
                    del pred,zz
            it+=1;log(f'{seed} {mode} {loss.item():.4f}',1+it,19)
if __name__=='__main__':go(sys.argv[-1],main,arms=modes,seeds=seeds)
