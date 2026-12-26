"""P4623 forecast audit. S and R are per pair, never per duplicate query."""
from p4623_learn import *
states=['none','true','swap','refresh'];methods=['plain','guard']
def ci23(x):
    x=np.asarray(x,dtype=float);n=len(x);v=x.reshape(n,-1).mean(1)
    b=np.random.default_rng(4623).integers(n,size=(8000,n))
    return [float(v.mean()),*np.quantile(v[b].mean(1),[.025,.975]).tolist()]
# Caller supplies h_A and h_B on the same fixed A-minus-B axis.
def srpair(h):return np.stack([(h[...,0]-h[...,1])/2,h.mean(-1)],-1)
def outcome(vals,rows):
    p=np.array([[r['target'],r['gold']]for r in rows])
    ix=(len(rows),)+(1,)*(vals.ndim-2)+(2,)
    u=np.take_along_axis(vals,p.reshape(ix),-1)
    return u[...,0]-u[...,1]
def h_effect(edit,base,v):
    # n x method x condition x direction x names x colours
    diff=outcome(edit,v)-outcome(base[:,None,[0,1,2,1],None],v)
    y=diff[...,2]-diff[...,3]
    return y-y[:,:,:1],diff
def accuracy(target,pre,ref):
    obs=target[:,0]>abs(target[:,1]);est=pre[:,0]>abs(pre[:,1])
    obj=dict(n=int(obs.sum()),detected=int((obs&est).sum()),positive=int(est.sum()),fp=int((~obs&est).sum()))
    for i,k in enumerate('SR'):
        x=target[:,i];p=pre[:,i];err=(x-p)**2
        rms=lambda u:float((u**2).mean()**.5)
        obj[k]=dict(mean=ci23(x),pred=float(p.mean()),abs=ci23(abs(x)),rms=rms(p-x),zero=rms(x),adv=ci23(x*x-err),overFrozen=ci23((ref[:,i]-x)**2-err),
            sign=int((p*x>0).sum()),corr=float(np.corrcoef(p,x)[0,1])if min(p.std(),x.std())>1.e-10 else None)
    return obj
def evaluate():
    check_write(V,1<<24)
    rows=panel();n=len(rows)
    f=np.load(checked23('predict1')/'forecast.npz');a=np.load(checked23('core1')/'out.npz')
    y=a['edits'].astype(float);b=a['base'].astype(float)
    report={};save={}
    name=a['names'].astype(float);marg=name[...,0]-name[...,1]
    for i,tag in enumerate(['training','held']):
        s1=marg[:,:,4*i:4*i+4]
        report[tag]=dict(hit=(s1>0).sum((0,2)).tolist(),four=(s1>0).all(2).sum(0).tolist(),plus=ci23(s1[:,1]-s1[:,0]),minus=ci23(s1[:,0]-s1[:,2]))
    print('held names',report['held'])
    print('step and combined norm',a['norms'].mean((0,3)).round(4))
    report['norm']=a['norms'].mean((0,3)).tolist()
    report['direction']=[ci23(a['direction'][:,i])for i in range(2)]
    K=f['K'];w=f['W'];j=K[:,0,1]/np.sqrt(K[:,0,0]*K[:,1,1])
    report['geometry']=dict(raw=ci23(j),corr=ci23(-j))
    for ii,tag in enumerate(['q13','q14','micro']):
        base=b[:,:,16:20]if ii==1 else b[:,:,12:16]
        edit=y[:,:,:,:,4*ii:4*ii+4]
        h,diff=h_effect(edit,base,rows)
        actual=srpair(h)
        save[tag]=actual;save[tag+'_gain']=diff
        table=report[tag]={}
        for mode,m in enumerate(methods):
            for j,state in enumerate(states[1:],1):
                obj=table[m+'_'+state]={}
                for q,cue in enumerate(['q5','q13']):
                    p=srpair(f['pred'][q,:,mode])*(.1 if ii==2 else 1.)
                    z=accuracy(actual[:,mode,j],p[:,j],p[:,1])
                    obj[cue]=z
                    if j!=2 and (cue=='q5' and ii==1 or cue=='q13' and ii!=1):
                        print(tag,m,state,cue,z['n'],z['positive'],z['detected'],np.round([[z[k][a]for a in ['zero','rms','corr']]for k in 'SR'],4))
        table['change']={}
        for mode,m in enumerate(methods):
            target=actual[:,mode,3]-actual[:,mode,1]
            p=srpair(f['pred'][:,:,mode,3]-f['pred'][:,:,mode,1])*(.1 if ii==2 else 1.)
            table['change'][m]={cue:accuracy(target,p[q],np.zeros_like(target))for q,cue in enumerate(['q5','q13'])}
    np.savez(V/'actual.npz',**save)
    write(V/'interaction.json',report)
if __name__=='__main__':evaluate()
