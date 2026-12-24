from p4606_seed import *
def split6(j):
    T=np.arange(32)*6+3*j; b0=np.arange(32)*6+3*(1-j)
    safe=np.r_[b0,b0+1,np.arange(32)*6+2,np.arange(32)*6+5]
    return T,safe,np.r_[T,safe]
def batch6(k,it):
    if k in ('XY','YX'):return (np.arange(32)//2)%2==((it//2)^int(k=='YX'))
    return np.ones(32,dtype=bool)
def margins6(s,z):
    out=[]
    for hue in [z,8-z]:
        a=s.copy().astype(float);b=a[np.arange(len(s)),hue]
        a[np.arange(len(s)),hue]=-np.inf
        out.append(b-np.logaddexp.reduce(a,axis=1))
    return np.concatenate(out)
def solve6(s,H,z,j,k,it):
    T,P0,all0=split6(j);mask=batch6(k,it)
    L=all0 if k in ('adapt1','fixed1') else np.r_[all0,P0+N]
    a=s[T].astype(float);orig=a[np.arange(32),z[T]];a[np.arange(32),z[T]]=-np.inf
    active=mask&((orig-a.max(1))<.25)
    C=H[np.ix_(L,L)];r=np.sqrt(np.diag(C));need(r.min()>0,'scale')
    C=C/r[None]/r[:,None]
    rhs=np.r_[active.astype(float),np.zeros(len(L)-32)]
    beta=np.linalg.solve(C+np.eye(len(L))*1e-4,rhs)
    alpha=np.zeros(N*2)
    if active.any():alpha[L]=beta/r/np.sqrt(beta@C@beta)
    return T[active],alpha
def decide6(prev,s,H,z,orig,active,j,a):
    T,P0,all0=split6(j);both=np.r_[P0,P0+N]
    old=margins6(prev,z);v=margins6(s,z)
    diff=v-old;drift=v-margins6(orig,z)
    predict=H@a
    rms=lambda x:float(np.sqrt(np.mean(x**2)))
    wanted=float(predict[active].mean())if len(active)else 0.
    got=float(diff[active].mean())if len(active)else 0.
    ratio=got/wanted if wanted>0 else 0.
    amp=rms(drift[both]);peak=float(abs(drift[both]).max())
    harm=int((orig[P0].argmax(-1)!=s[P0].argmax(-1)).sum())
    test=[amp<=.65,peak<=3,harm<=4,ratio>=.25]
    return dict(gain=got,pred=wanted,ratio=ratio,drift=amp,peak=peak,harm=harm,passes=test,
                grow=bool(.5<=ratio<=1.5 and amp<=.35 and peak<=1.5),ok=bool(all(test)),
                actualRMS=rms(diff[both]),linearRMS=rms(predict[both]),err=rms((diff-predict)[both]))
def train(p,d):
    sd=V6/p['design']['seed']/'local';check(sd/'index.json',p['design']['source'])
    check(V6/'learn.md',p['design']['rule'])
    doc,log,ids,x0,score,group,block=setup62(p,d);del x0
    ix,z,bd=design6()
    origin=np.load(sd/'scores.npy')
    base=cuda(np.load(sd/'hs20.npy'))
    A=cuda(np.load(LD/'a0.npy',mmap_mode='c'));K=A@A.T;del A
    tmp=ROOT/'tests/gpt5_temp'/('p4606_'+p['stage']);tmp.mkdir(exist_ok=False)
    H0=np.load(sd/'H.npy')
    jobs=[(k,j)for k in steps6()for j in range(2)]
    hist={};points={};progress=0
    for k,j in jobs:
        hist[k+str(j)]=dict(radius=bd[j]/4,visits=[],accepted=[],path=0.)
    states={k+str(j):dict(s=origin,H=H0,der=sd/'d.npy',acc=None) for k,j in jobs}
    read=lambda path:cuda(np.load(path,mmap_mode='c'))
    def cumulative(st):
        if st['acc'] is not None:return read(st['acc'])
        return t.zeros((N*33,5120),device='cuda')
    def dotval(x,y):return float((x.double()*(K@y).double()).sum())
    for it in range(4):
        check_write(tmp,17*2**30)
        proposals=[];keys={};incr={};records={};xlist=[];rows=[]
        for k,j in jobs:
            label=k+str(j);st=states[label];h=hist[label];T,P0,sub=split6(j)
            active,alpha=solve6(st['s'],st['H'],z,j,k,it)
            points[f'{it}_{label}_H']=st['H']
            points[f'{it}_{label}_s']=st['s']
            points[f'{it}_{label}_alpha']=alpha
            records[label]=(active,alpha,[])
            if not len(active):continue
            sig=(st['acc'],st['der'],j,alpha.tobytes())
            if sig not in incr:
                D=read(st['der']).view(2,N,33,5120)
                u=(D*cuda(alpha).float().view(2,N,1,1)).sum(0).flatten(0,1)
                unit=dotval(u,u)**.5
                need(abs(unit-1)<.001,'unit')
                path=tmp/f'inc{it}_{label}.npy'
                np.save(path,u.cpu().numpy());incr[sig]=path
                del D,u
            u=read(incr[sig]);old=cumulative(st)
            for scale in ([1] if k.startswith('fixed') else [1,.4]):
                step=scale*h['radius'];key=(sig,step)
                if key not in keys:
                    keys[key]=len(proposals)
                    val=old+step*u
                    xx=(K@val).view(N,33,5120)+base
                    xlist.append(xx[sub].cpu());rows.extend(ix[sub]);proposals.append((j,sub))
                    del val,xx
                records[label][2].append((keys[key],step,incr[sig]))
            del u,old
        need(len(xlist)>0,'active')
        paths=[];ids0=t.tensor(rows,device='cuda')
        x=t.cat(xlist).cuda();del xlist
        log('trial '+str(it)+' rows '+str(len(x)),it*10,40)
        with t.no_grad():
            for lo in range(20,40,4):
                if it<3:
                    fn=tmp/f'checkpoint{lo}.npy'
                    np.save(fn,x.cpu().numpy());paths.append(fn)
                with group(lo,lo+4)as L:
                    for v in x.split(16):
                        for layer in L:v.copy_(block(layer,v))
                    del v,layer
                del L
                log('forward '+str(lo),it*10+(lo-20)//4+1,40)
            outs=score(x,ids0).cpu().numpy().reshape(-1,160,11)
            need(np.isfinite(outs).all(),'scores')
        last=x.cpu() if it<3 else None
        del x
        chosen=defaultdict(list)
        for k,j in jobs:
            label=k+str(j);st=states[label];h=hist[label];T,P0,sub=split6(j)
            active,alpha,opts=records[label]
            trials=[];best=None
            for row,step,inc in opts:
                s=st['s'].copy();s[sub]=outs[row]
                v=decide6(st['s'],s,st['H'],z,origin,active,j,step*alpha)
                points[f'{it}_{label}_trial{len(trials)}']=s
                trials.append(dict(v,length=step,row=row))
                if best is None and (k.startswith('fixed') or v['ok']):best=(len(trials)-1,row,step,inc,s,v)
            h['visits'].append(dict(active=active.tolist(),trials=trials,choice=best[0] if best else -1))
            if best:
                a0,row,step,inc,s,v=best
                u=read(inc)*step;val=cumulative(st)+u
                length=dotval(u,u)**.5;net=dotval(val,val)**.5
                need(abs(length/step-1)<.001,'length')
                h['path']+=length;h['accepted'].append(dict(it=it,length=length,net=net))
                if not k.startswith('fixed'):h['radius']=min(bd[j]/4,step*(1.4 if v['grow'] else 1))
                if it<3:chosen[row].append(label)
                st['s']=s;st['acc']=d/(label+'.npy')
                np.save(st['acc'],val.cpu().numpy())
                del u,val
            elif opts:h['radius']*=.5
            if it==1 and k in ('XY','YX'):np.save(d/(label+'_mid.npy'),cumulative(st).cpu().numpy())
            if it==3 and not st['acc']:np.save(d/(label+'.npy'),cumulative(st).cpu().numpy())
            points[f'{it}_{label}_end']=st['s']
        for v in incr.values():v.unlink()
        log('accepted '+str(it)+' '+str(sum(v['visits'][-1]['choice']>=0 for v in hist.values())),it*10+5,40)
        save(d/'progress.json',hist);np.savez(d/'points.npz',**points)
        if chosen:
            selected=np.array(list(chosen))
            sls=(selected[:,None]*160+np.arange(160)).ravel()
            which=np.concatenate([proposals[i][1]for i in selected])
            M=len(which)
            x=last[sls].cuda().requires_grad_(True)
            s=score(x,ids0[sls])
            need(float(abs(s.detach()-cuda(outs[selected].reshape(-1,11))).max())<.0005,'checkpoint')
            gg=[t.autograd.grad(f63(s,cuda(y)).sum(),x,retain_graph=j==0)[0] for j,y in enumerate((z[which],8-z[which]))]
            del s,x,last
            alive={st['der']for label,st in states.items() if not any(label in v for v in chosen.values())}
            for path in tmp.glob('g_*.npy'):
                if path not in alive:path.unlink()
            for lo in reversed(range(20,40,4)):
                fn=paths.pop();orig=cuda(np.load(fn,mmap_mode='r')[sls]);fn.unlink()
                with group(lo,lo+4)as L:
                    for i in range(0,M,16):
                        sl=slice(i,i+16);u=orig[sl].detach().requires_grad_(True);h=u
                        for layer in L:h=block(layer,h)
                        for a,g in enumerate(gg):g[sl].copy_(t.autograd.grad(h,u,g[sl],retain_graph=not a)[0])
                        del h,u,layer
                del orig,L
                log('backward '+str(lo),it*10+6+(36-lo)//4,40)
            del g
            for r,row in enumerate(selected):
                _,sub=proposals[row]
                D=t.zeros((2,N,33,5120),device='cuda')
                for j,g in enumerate(gg):
                    D[j,sub]=g[160*r:160*(r+1)]
                H=gram6(K,D)
                path=tmp/f'g_{it}_{row}.npy'
                np.save(path,D.cpu().numpy())
                for label in chosen[row]:states[label].update(der=path,H=H)
                del D,g
            del gg
        else:
            for path in paths:path.unlink()
        log('complete '+str(it+1),10*(it+1),40)
    for path in tmp.glob('g_*.npy'):path.unlink()
    tmp.rmdir()
if __name__=='__main__':
    k=sys.argv[1];sd=ok6(k)
    start6(sys.argv[-1],train,seed=k,source=sha(sd/'index.json'),rule=sha(V6/'learn.md'))
