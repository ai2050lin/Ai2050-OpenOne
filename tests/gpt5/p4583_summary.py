"""Paired prediction scores, absolute and relative error budgets, forecast to intervention sign."""
from p4583_eval import *
from p4583_causal import grouped,holm
def results():
    need(jsonread(EV/'index.json')['state']=='completed','eval')
    pp=jsonread(PA)['plants'];sel=np.array([not z['train']for z in pp])
    fext=np.array([z['family']for z in pp])[sel]
    def aggregate(x,id,n):
        a=np.zeros((n,*x.shape[1:]),'f8');np.add.at(a,id,x);return a
    tests={};summary={}
    for tag in ('','transfer'):
        metric=np.load(EV/(tag+'metric.npz'));need(metric['labels'].tolist()==labels,'order')
        names=fext if tag else fam;rr=grouped(names)
        idx=metric['owner']//4
        for key,ss in ([('transfer',np.ones(len(names),bool))] if tag else [('primary',keep),('newgenus',keep&novel)]):
            out={}
            for lab,arr in [('V',metric['v'][:,0]),('D',metric['v'][:,1]),('H',metric['h'])]:
                vals=aggregate(arr,idx,len(names))
                den=vals[:,0];k=labels.index('cross_joint')
                sc={name:rr(den-vals[:,i],den,ss)for i,name in enumerate(labels)}
                out[lab]=sc
                for ref in ('direct','old','linear_joint','fixed_joint','add_joint','self_joint','cross_teacher','ablate'):
                    r=rr(vals[:,labels.index(ref)]-vals[:,k],den,ss,True)
                    sc['gt_'+ref]=r
                    if lab=='D'and key=='primary'and ref in ('fixed_joint','add_joint','self_joint','cross_teacher'):tests[ref]=r
            summary[key]=out
            print(key,'pieces',ss[idx].sum(),flush=True)
            for name in labels:
                print(name,*[round(out[x][name]['value']*100,3)for x in 'HVD'])
    holm(tests)
    ok=all(z['ok']for z in tests.values())and all(summary['primary'][x]['gt_direct']['value']>0 for x in 'VD')
    print('primary tests',tests)
    base=np.load(EV/'truth.npy')[:,keep[id0]].sum(1)
    err=np.load(EV/'diag.npy')[:,:,keep[id0]].sum(2)
    old=np.load(OUT/'steps.npz')
    traces=dict(raw=base[:,3].tolist(),mean=base[:,4].tolist(),floor=(base[:,4]-base[:,5]).tolist(),
        old=old['roll'][:12,keep,-1].sum(1).tolist())
    for i,k in enumerate(labels[3:-1]):
        q=err[i]
        traces[k]=dict(single=q[:,0].tolist(),local=q[:,1].tolist(),teacherSum=q[:,2].tolist(),free=q[:,3].tolist(),
        singleR=(1-q[:,0]/base[:,0]).tolist(),localR=(1-q[:,1]/base[:,0]).tolist(),freeR=(1-q[:,3]/base[:,3]).tolist(),
        attentionR=float(1-q[::2,0].sum()/base[::2,0].sum()),mlpR=float(1-q[1::2,0].sum()/base[1::2,0].sum()))
        need(abs(traces[k]['freeR'][-1]-summary['primary']['H'][k]['value'])<1e-5,'diag')
    bridge={}
    logits=np.load(CA/'score.npy').astype(float)
    er=np.var(logits-logits[:,9:10],axis=-1).reshape(len(pp),2,2,11)
    truth=(er[...,3]-er[...,2])[sel]
    lengths=np.array([list(map(len,z['token']))for z in pp])
    valid=(lengths==lengths[np.arange(len(pp))^1])[:,::-1]
    target=(valid&sel[np.arange(len(pp))^1,None])[sel]
    mask=np.repeat(target[:,:,None],2,axis=2)
    rr=grouped(fext)
    for k,x in np.load(EV/'bridge.npz').items():
        v=x.reshape(len(fext),2,2,2)
        need(np.isfinite(v[mask]).all(),'bridge')
        for i,part in enumerate('VD'):
            sign=np.sign(v[...,i]);hits=.5+.5*sign*np.sign(truth)
            z=np.where(mask,hits,0).sum((1,2))
            n=mask.sum((1,2))
            bridge[k+part]=rr(z,n,n>0)
            bridge[k+part]['questions']=int(n.sum())
            bridge[k+part]['closer']=float((sign[mask]>0).mean())
    print('bridge',[(k,round(v['value'],4))for k,v in bridge.items()])
    save(R83/'summary.json',dict(metrics=summary,tests=tests,passed=ok,trace=traces,bridge=bridge))
if __name__=='__main__':results()
