"""P4732 closed-set scores, full-vocab diagnostics and telescoping ledger."""
from p4732_panel import *
def center(x):
    return x-x.mean(-1,keepdims=True)
def sq(v):return (v*v).sum(-1)
def gain(e,b):return 100*(1-e.sum()/max(1e-12,b.sum()))
def score(tag):
    d=R/tag
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    doc=read(R/(tag+'.json')); rr=doc['rows'][256:]
    a=read(d/'arms.json');S=np.load(d/'scores.npz')
    L=S['logits'].astype(float);T=S['tokens'][:,:,0];K=S['kl']
    path=np.load(d/'path.npz')['logits'].astype(float)
    assert np.max(abs(path[-1]-L))<.005
    D=np.load(d/'discover.npz');U=np.load(d/'units.npz');F=np.load(d/'forecast.npz')
    ix=D['ix'];an=int(D['anchor'])
    assert not set(ix)&set(D['active'])
    assert not set(ix)&set(D['control'])
    assert len(set(ix))==128
    assert not set(x['obj'] for x in rr)&set(x['obj'] for x in doc['rows'][:256])
    assert np.array_equal(T[0],T[a.index('true')])
    assert np.isfinite(K).all() and np.isfinite(L).all()
    for name in ('discover','forecast'):assert sha(d/(name+'.npz'))==read(d/(name+'.json'))['sha']
    y=center(L)
    e=sq(y-y[0]);err={arm:v for arm,v in zip(a,e)}
    pred=L.argmax(-1)
    gold=np.array([r['gold'] for r in rr]);split=np.array([r['split'] for r in rr])
    g=np.array(doc['cols']).ravel()[gold]
    report={'anchorIndex':an,'top':ix[:32].tolist(),'anchorRank':int(np.where(ix==an)[0][0]+1)if an in ix else None}
    X=(U['g']*U['u'])[:,:,:32].astype(float)
    delta=X[0]@U['columns'].T
    def act(k):return sq((X[0]-F[k][:,:32])@U['columns'].T)
    q=split=='new'
    assert q.sum()==188
    def bt(x):
        x=x[q].reshape(47,4).mean(1)
        idx=np.random.default_rng(4732).integers(47,size=(10000,47))
        lo,hi=np.quantile(x[idx].mean(1),[.025/12,1-.025/12])
        return [float(x.mean()),float(lo),float(hi)]
    report['primary']={k:bt(err[u]-err[v]) for k,u,v in [('off','cut_activity','ctrl_activity'),('only','onlyActive','only'),('forecast','fill_mean','fill_h14'),('route','bothActive','bothTrue')]}
    for sub in ['new','old','flower','anchor']:
        sel=split==sub
        rec={'n':int(sel.sum())}
        for i,arm in enumerate(a):
            rec[arm]=dict(err=float(e[i,sel].mean()),gain=gain(e[i,sel],e[a.index('off32'),sel]),kl=float(K[i,sel].mean()),
                         full=int((T[i,sel]==g[sel]).sum()),correct=int((pred[i,sel]==gold[sel]).sum()),
                         changed=int((pred[i,sel]!=pred[0,sel]).sum()),flip=int((T[i,sel]!=T[0,sel]).sum()),
                         lost=int(((pred[0]==gold)&(pred[i]!=gold)&sel).sum()))
        rec['activation']={k:gain(act(k)[sel],act('mean')[sel]) for k in ['h0','h8','h14','product']}
        rec['vsmean']={k:gain(err['fill_'+k][sel],err['fill_mean'][sel])for k in ['h0','h8','h14','product']}
        rec['blocking']={}
        for name in ['partV','part','name','both','background','early','late']:
            rec['blocking'][name]={k:gain(err[name+k][sel],err[name][sel])for k in ['True','Active','h14','mean','Off']if name+k in err}
        rec['extra']={k:gain(err['cut_'+k][sel],err['ctrl_'+k][sel])for k in ['activity','rand','pc']}
        report[sub]=rec
    # For pairs remove all question-level common effects, then contrast inner against outer
    obj=y[:,q].reshape(len(a),47,2,2,11)
    err2={}
    for label,v in [('within',obj-obj.mean(1,keepdims=True)),('contrast',np.diff(obj,axis=3)),('individual',np.diff(obj-obj.mean(1,keepdims=True),axis=3))]:
        es=sq(v-v[0])
        err2[label]={k:gain(es[a.index('fill_'+k)],es[a.index('fill_mean')])for k in ('h0','h8','h14','product')}
    report['separation']=err2
    apple={}
    for j in np.where(split=='anchor')[0]:
        apple[rr[j]['part']]={arm:[float(L[i,j,9]),float(L[i,j,4]),float(L[i,j,9]-L[i,j,4]),int(T[i,j]),vocab[pred[i,j]]]for i,arm in enumerate(a)}
    report['apple']=apple
    k0=doc['model']['blocks']-6
    stages=[f'B{k0}']+[f'B{i} {k}'for i in range(k0+1,k0+6)for k in ['attn','MLP']]
    with (R/(tag+'_ledger.csv')).open('w',encoding='utf8',newline='')as f:
        w=csv.writer(f);w.writerow(['object','frame','part','arm','stage','white_minus_green','effect_vs_natural','step_change_of_effect'])
        m=path[:,:,:,9]-path[:,:,:,4]
        for j in np.flatnonzero(q|(split=='anchor')):
            for arm in ['anchor','off32','fill_h14','both','bothTrue']:
                diff=m[:,a.index(arm),j]-m[:,0,j]
                for stage,z,v,b in zip(stages,m[:,a.index(arm),j],diff,np.diff(diff,prepend=0)):
                    w.writerow([rr[j]['name'],rr[j]['frame'],rr[j]['part'],arm,stage,z,v,b])
    write(R/f'{tag}_report.json',report)
    print(tag,report['primary'],report['anchorRank'],report['new']['vsmean'],report['separation']['individual'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:score(tag)
