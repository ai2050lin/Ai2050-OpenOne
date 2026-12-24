"""Exploratory positive control with one common rehearsed direction after both batches."""
from p4607_match import *
from p4607_verify import count7
LENGTHS=list(np.arange(2.,8.,.5))
def groups(d):
    m=jsonread(d/'selected.json');out=[]
    for pair,slot,counts in zip(m['sets'],m['slots'],m['counts']):
        if slot is None or min(map(sum,counts[slot]))<32:out.append(pair)
    return out
def choose7(rows):
    return next((i for i,(a,b)in enumerate(rows)if matchable(a,b)and min(sum(a),sum(b))>=32),None)
@t.no_grad()
def joint7(p,d):
    spec=p['design'];ld=V7/spec['train']/'local'
    check(ld/'index.json',spec['source']);check(V7/'joint.md',spec['rule'])
    X=spec['sets'];jobs=[(k,j)for pair in X for k in pair for j in range(2)]
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    ix,z,_=design6();root=V6/'train1/local'
    old=cuda(np.load(SS/'hs20.npy'));A=cuda(np.load(LD/'a0.npy',mmap_mode='c')).double()
    K=A@A.T
    def read(k,j):
        v=t.zeros((N*33,5120),device='cuda',dtype=t.double)
        rc=cuda(rows7(take7(j)))
        v[rc]=sum(cuda(np.load(ld/(k+str(j)+str(i)+'.npy'))).double()for i in range(2))
        return v
    def norm(u):return float(((K@u)*u).sum().sqrt())
    boosts=[];norms=[]
    for j in (0,1):
        path=root/('fixed2'+str(j)+'.npy')
        check(path,jsonread(V6/'final.json')['files'][path.relative_to(ROOT).as_posix()])
        w=cuda(np.load(path)).double();norms.append(norm(w));boosts.append(w/norms[-1])
    starts=[];idx=[]
    for k,j in jobs:
        T=take7(j)[:32];m=K[cuda(rows7(T))]
        u=m@read(k,j);r=m@boosts[j]
        for a in LENGTHS:
            starts.append(old[cuda(T)]+(u+a*r).float().view(32,33,5120));idx.extend(ix[T])
    y=t.cat(starts);del starts,r,m,old,u,w
    for lo in range(20,40,4):
        with group(lo,lo+4)as L:
            for a in y.split(16):
                for l in L:a.copy_(block(l,a))
            del a,l
        del L;log('calibration '+str(lo),1+(lo-20)//4,27)
    cal=score(y,cuda(np.array(idx))).cpu().numpy().reshape(len(X),2,2,len(LENGTHS),32,11)
    del y
    counts=(cal.argmax(-1)==z[::6]).sum(-1).transpose(0,3,1,2).tolist()
    slots=[choose7(v) for v in counts]
    np.save(d/'teacher.npy',cal)
    save(d/'selected.json',dict(lengths=LENGTHS,sets=X,counts=counts,slots=slots,hash=sha(d/'teacher.npy'),time=time.time(),norm=norms))
    print('joint',counts,slots)
    log('sealed',6,27)
    if all(i is None for i in slots):log('unmatched',27,27);return
    sel,pairs,Z,pix,_,_=ids5()
    orig=np.load(SD/'plus.npy',mmap_mode='r');rows=np.load(SD/'ix.npz')['rows']
    full=cuda(orig[np.searchsorted(rows,pix)])
    gram=t.empty((512*33,N*33),device='cuda',dtype=t.double)
    with group(19,20)as L:
        for i in range(0,len(full),16):
            sl=slice(i,i+16);taps=[]
            full[sl]=block(L[0],full[sl],taps=taps)
            gram[i*33:(i+16)*33]=taps[-1][0].flatten(0,1).double()@A.T
        del taps
    del A,L
    pending=[];tags=[];coords={};refs={};net={}
    for g,slot in enumerate(slots):
        if slot is None:continue
        a=LENGTHS[slot]
        for i,k in enumerate(X[g]+['only','budget']):
            label=str(g)+'_'+k
            for j in (0,1):
                key=label+str(j)
                delta=boosts[j]*(a+(4.8 if k=='budget'else 0.))
                if i<2:
                    delta=delta+read(k,j);refs[key]=cal[g,i,j,slot]
                net[key]=norm(delta)
                u=t.empty_like(full)
                for h0 in range(0,512,32):
                    sl=slice(h0,h0+32)
                    u[sl]=full[sl]+(gram[h0*33:(h0+32)*33]@delta).float().view(32,33,-1)
                pending.append(u.cpu());tags.append(key);coords[key]=j
                log('project '+key,6+len(tags),27)
    del gram,K,full,u,delta,boosts
    y=t.cat(pending).cuda();del pending
    for lo in range(20,40,2):
        with group(lo,lo+2)as L:
            for a in y.split(16):
                for l in L:a.copy_(block(l,a))
            del a,l
        del L
        if lo%4==2:log('transfer '+str(lo),23+(lo-22)//4,27)
    out=score(y,cuda(np.tile(pix,len(tags)))).cpu().numpy().reshape(-1,512,11)
    all0=dict(zip(tags,out));np.savez(d/'scores.npz',**all0)
    err=max(float(abs(all0[k][monitored(coords[k])[:32]]-v).max())for k,v in refs.items())
    flip=sum(int((all0[k][monitored(coords[k])[:32]].argmax(-1)!=v.argmax(-1)).sum())for k,v in refs.items())
    save(d/'check.json',dict(error=err,flips=flip,net=net))
    need(err<.0005 and flip==0 and np.isfinite(out).all(),'teacher')
def analyze(tag):
    d=ok7(tag);u=jsonread(d/'selected.json');check(d/'teacher.npy',u['hash'])
    sel,pairs,z,ix,_,_=ids5();ref=np.load(G/'base.npy')[ix].reshape(32,16,11).argmax(-1)
    pre=np.load(SR/'scores.npz')['right0'][:32];out={}
    for g,(pair,slot)in enumerate(zip(u['sets'],u['slots'])):
        assert choose7(u['counts'][g])==slot
        if slot is None:continue
        raw=np.load(d/'scores.npz');labels=pair+['only','budget']
        result={};shared=[]
        for i,k in enumerate(labels):
            y=np.stack([raw[str(g)+'_'+k+str(j)].reshape(32,16,11)for j in range(2)])
            r,h,b0=count7(y.argmax(-1),ref,z)
            if i<2:
                shared.append((h,b0));assert r['directions']==u['counts'][g][slot][i]
            gold=np.array([p['gold']for p in pairs]);idx=np.arange(32)
            delta=np.stack([y[j,:,j*6]-pre[:,j*6]for j in range(2)],axis=1)
            shift=np.linalg.lstsq(np.eye(11)[z]-np.eye(11)[gold],delta[idx,:,z]-delta[idx,:,gold],rcond=None)[0].T
            r['uniform']=count7((pre[None]+shift[:,None,None]).argmax(-1),ref,z)[0]
            result[k]=r
        c=shared[0][0][:,:,0]&shared[1][0][:,:,0]
        out[pair[0]]=dict(length=LENGTHS[slot],results=result,common=int(c.sum()),intersection=[[int(q[c].sum())for q in v]for v in shared])
    save(V7/(tag+'_score.json'),out);print(out)
if __name__=='__main__':
    if len(sys.argv)==2:analyze(sys.argv[1])
    else:
        ld=ok7(sys.argv[1]);d=ok7(sys.argv[2]);X=groups(d)
        if X:launch7(sys.argv[3],joint7,train=sys.argv[1],source=sha(ld/'index.json'),sets=X,rule=sha(V7/'joint.md'),match=sha(d/'index.json'))
        else:print('matched without rehearsal')
