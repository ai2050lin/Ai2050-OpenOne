"""Exploratory geometry on the natural first-color axis and cross-model comparison."""
from p4660_metrics import *

def axial(v,winner):
    # The unit direction for one logit vs the equal-weight mean of the other ten.
    axis=units(center(np.eye(11)[winner]))
    return (v*axis).sum(1)[:,None]*axis

def analyse(tag):
    items=read(B/'pairs.json')
    refs=np.load(B/'test_refs.npy')
    complete=(refs>=0).all((0,2))
    first=np.array([a['gold']for a in items])
    nonwhite=complete&(first!=colors.index('white'))
    base,delta,J,_=measurements(tag,True)
    _,_,old,mask=measurements(tag,False)
    pred=np.load(B/(tag+'_prediction.npz'))
    ans=[]
    for j in (0,1):
        assert (base[j,:,0].argmax(-1)==first).all()
        stats={}
        decompose(stats,delta[j])
        svd_test(stats,old[:,j,mask[j]],J[:,j])
        for g,r in enumerate(roles):
            source=base[j,:,2]
            joint=delta[j,:,g,2,2]
            axis=axial(joint,first)
            stats[r+'_winnerAxis']=(squared(axis),squared(joint))
            stats[r+'_competitors']=(squared(joint-axis),squared(joint))
            predicted=pred['rank2'][j,:,g,2,2]
            stats[r+'_rank2']=(squared(joint)-squared(joint-predicted),squared(joint))
            stats[r+'_flip']=(np.argmax(base[j,:,0]+delta[j,:,g,2,0],axis=-1)!=first,1)
            stats[r+'_cos']=(inner(units(joint+source),units(source))*11,1)
        ans.append(dict(all=summarize(items,complete,stats),nonwhite=summarize(items,nonwhite,stats),
            targets=int(nonwhite.sum()),groups=len({a['group']for a,ok in zip(items,nonwhite) if ok})))
    write(B/(tag+'_edges.json'),ans)
    print(tag,ans[0]['targets'],ans[0]['groups'])

def agreement():
    items=read(B/'pairs.json')
    refs=np.load(B/'test_refs.npy')
    complete=(refs>=0).all((0,2))
    signals=[measurements(tag,True)[1]for tag in tags]
    output=[]
    for j in (0,1):
        stats={}
        for g,r in enumerate(roles):
            for q,key in [(0,'score'),(2,'derivative')]:
                u,v=[units(signal[j,:,g,2,q])for signal in signals]
                same=np.sum(u*v,axis=-1)
                gold=np.array([a['gold']for a in items])
                eligible=(gold[:,None]==gold[None,:])&complete[None,:]
                eligible&=np.arange(len(gold))[:,None]//2!=np.arange(len(gold))[None,:]//2
                assert eligible[complete].any(1).all()
                control=(eligible*(u@v.T)).sum(1)/np.maximum(eligible.sum(1),1)
                stats[r+'_'+key]=(same,1)
                stats[r+'_'+key+'_gain']=(same-control,1)
        output.append(summarize(items,complete,stats))
    write(B/'agreement.json',output)
if __name__=='__main__':
    check_write(B,128<<20)
    with threadpool_limits(limits=4):
        for tag in tags:analyse(tag)
        agreement()
