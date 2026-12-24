from p4607_solver import *
def jobs7():
    return [(k,j,k+str(j))for k in ARMS for j in range(2)]
def small7(x,ix,score,group,block,log,offset,total):
    with t.no_grad():
        for lo in range(20,40,4):
            with group(lo,lo+4)as L:
                for h in x.split(16):
                    for l in L:h.copy_(block(l,h))
                del l,h
            del L;log('forward '+str(lo),offset+(lo-20)//4+1,total)
        return score(x,cuda(ix)).cpu().numpy().reshape(-1,160,11)
def delta7(x):return x[...,:10].astype(float)-x[...,10:]
def rows7(sub):return (33*sub[:,None]+np.arange(33)).ravel()
def teach7(p,d):
    seed=V7/p['design']['seed']/'local';check(seed/'index.json',p['design']['source'])
    check(V7/'solver.md',p['design']['solver'])
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    ix,z,_=design6()
    base=cuda(np.load(SS/'hs20.npy'))
    H=np.load(seed/'H.npy');s=np.load(seed/'s.npy')
    A=cuda(np.load(LD/'a0.npy',mmap_mode='c')).double()
    K=A@A.T;del A
    jobs=jobs7();n=len(jobs);step=p['design']['step']
    state={};stats={};trace={};total=64
    ids0=ix[np.concatenate([take7(j)for k,j,label in jobs])]
    def make(job,it,cur,H0,D):
        k,j,label=job;sub=take7(j);prefix=label+str(it)
        alpha,linear,diag,C,scale=fit7(H0,cur,sub,k,it,step)
        u=t.einsum('ic,cijd->ijd',cuda(alpha).float(),D).flatten(0,1)
        rc=cuda(rows7(sub));M=K[rc][:,rc]
        v=M@u.double()
        length=float((v*u.double()).sum().sqrt())
        need(abs(length/step-1)<.001,'budget')
        update=v.float().view(160,33,-1)
        start=base[cuda(sub)] if not it else state[label][0].cuda()+state[label][1].cuda()
        state[label]=(start.cpu(),update.cpu())
        np.save(d/(prefix+'.npy'),u.cpu().numpy())
        diag.update(length=length)
        stats[prefix]=diag
        trace.update({prefix+'_start':cur,prefix+'_alpha':alpha,prefix+'_linear':linear,prefix+'_C':C,prefix+'_sd':scale})
    def batch(q):
        return t.cat([state[r][0]+q*state[r][1]for _,_,r in jobs]).cuda()
    def seal(it,offset):
        small=small7(batch(.4),ids0,score,group,block,log,offset,total)
        data={}
        for v,(_,_,label) in zip(small,jobs):
            prefix=label+str(it)
            lin=trace[prefix+'_linear'];x=delta7(trace[prefix+'_start'])
            a=delta7(v)-x
            data[prefix]=np.stack([x,x+lin,x+a/.4,x+lin+(a-.4*lin)/.16])
            trace[prefix+'_probe']=v
        f=d/('forecast'+str(it)+'.npz');np.savez(f,**data)
        need(all(np.isfinite(v).all() for v in data.values()),'forecasts')
        save(d/('seal'+str(it)+'.json'),dict(file=sha(f),time=time.time(),method=['zero','linear','scale','quadratic']))
        save(d/'stats.json',stats)
        np.savez(d/'trace.npz',**trace)
        log('sealed '+str(it)+' '+sha(f)[:12],offset+6,total)
    D0=cuda(np.load(seed/'D.npy',mmap_mode='c'))
    for r,job in enumerate(jobs):
        sub=take7(job[1]);idx=indices7(sub)
        make(job,0,s[sub],H[np.ix_(idx,idx)],D0[:,cuda(sub)])
        if r%4==3:log('start proposals '+str(r+1),r//4+1,total)
    del D0,H;seal(0,3)
    # Second-step derivatives computed on the first realised state, before the next probe.
    for g in range(3):
        check_write(d,9*2**30)
        jj=jobs[g*4:g*4+4];stack=t.cat([state[label][0]+state[label][1]for _,_,label in jj]).cuda()
        out,D=jac7(stack,cuda(ids0[640*g:640*g+640]),score,group,block,log,9+14*g,total)
        del stack
        for i,job in enumerate(jj):
            k,j,label=job;sl=slice(i*160,(i+1)*160)
            cur=out[sl];trace[label+'0_end']=cur
            rc=cuda(rows7(take7(j)));dd=D[:,sl]
            G0=gram7(K[rc][:,rc].float(),dd)
            np.save(d/(label+'_H.npy'),G0.astype('f'))
            make(job,1,cur,G0,dd);del G0,dd
            log('second '+label,20+14*g+i,total)
        del D
    seal(1,51)
    y=small7(batch(1.),ids0,score,group,block,log,57,total)
    for a,(_,_,label)in zip(y,jobs):trace[label+'1_end']=a
    need(all(np.isfinite(v).all()for v in trace.values()),'finite')
    np.savez(d/'trace.npz',**trace)
    log('done',64,total)
if __name__=='__main__':
    a,tag=sys.argv[1:3];sd=ok7(a)
    launch7(tag,teach7,seed=a,source=sha(sd/'index.json'),solver=sha(V7/'solver.md'),step=float(sys.argv[3])if len(sys.argv)>3 else 2.4)
