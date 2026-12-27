"""Sealed forecasts versus held-out responses. All intervals resample complete quartets."""
from p4693_predict import *
from p4690_stats import ci

def load_data(tag):
    path=B/tag[0]
    old.verify(B/'seal.json')
    for f,h in read(path/'done.json').items():
        assert sha(path/f)==h
    lock=read(path/'lock.json')
    assert lock['digest']==sha(path/'forecast.npz') and lock['source']==sha(prior/'final.json')
    assert lock['code']==sha(ROOT/'tests/gpt5/p4693_predict.py')
    for k,h in lock['features'].items():assert sha(path/f'f{k}.npy')==h
    log=(path/'progress.log').read_text()
    assert log.index(' B13 ')<log.index(' locked ')<log.index(' B14 ')
    doc=read(B/f'{tag}.json')
    return path,doc,dict(np.load(path/'arms.npz')),dict(np.load(path/'forecast.npz'))

def error(a,b):
    return abs(margins(a-b)).mean(1)

def gap(y):
    sort=np.sort(y,axis=-1)
    return sort[:,-1]-sort[:,-2]

def win(y):
    return y.argmax(1)

def competition(start,donor,end):
    different=start!=donor
    return dict(n=int(len(end)),unequal=int(different.sum()),follow=int(((end==donor)&different).sum()),
                third=int(((end!=donor)&(end!=start)&different).sum()),hurt=int(((end!=start)&~different).sum()))

def assessment(x,y,z,a,b,c,mask):
    initial,dest,end=[win(v[mask])for v in [x,y,z]]
    predicted,source,final=[win(v[mask])for v in [a,b,c]]
    change=initial!=end
    signal=predicted!=final
    third=(initial!=dest)&(end!=dest)&change
    guess=(predicted!=source)&(final!=source)&signal
    exact=(initial==predicted)&(end==final)
    return dict(changes=int(change.sum()),tp=int((change&signal).sum()),fp=int((~change&signal).sum()),
        strict=int((change&exact).sum()),third=int(third.sum()),thirdTP=int((third&guess).sum()),
        thirdFP=int((~third&guess).sum()),thirdExact=int((third&exact&(source==dest)).sum()),
        hit=int((final==end).sum()))
def evaluate(tag):
    path,doc,z,p=load_data(tag)
    i,j=np.array(doc['edges']).T
    y=center(z['base'])
    u=center(z['dynamic'])
    g=i//8
    groups=np.arange(len(y))//8
    first=p['natural'][i]
    response={}
    for key in ['mean','h0','h4','h8','h14','natural']:
        errors=error(p[key],y)
        response[key]=dict(mae=ci(errors,groups),vsModel=ci(errors-error(p['natural'],y),groups),
                   hit=int((win(p[key])==win(y)).sum()))
    info=dict(natural=response)
    for key in ['mean','h0','h4','h8','h14','natural']:
        print(tag,key,np.round(response[key]['mae'],3),response[key]['hit'])
    truegap=gap(y[j])
    mask=(truegap<=1)
    predlow=gap(p['donor'])<=1
    info['weakDetection']=dict(n=int(mask.sum()),detected=int((mask&predlow).sum()),fp=int((~mask&predlow).sum()))
    valid=np.array([set(r['ids'][r['lo']:r['hi']])for r in doc['rows']],object)
    disjoint=np.array([valid[a].isdisjoint(valid[b])for a,b in zip(i,j)])
    for label,select in [('all',g>=0),('low',mask),('mid',(truegap>1)&(truegap<=3)),('high',truegap>3),
                       ('estimatedLow',predlow),('disjoint',disjoint),('first',i%8<4),('second',i%8>=4)]:
        def avg(v):
            return ci(v[select],g[select]) if select.any()else None
        eps=u-y[j]
        err=error(eps,p['epsilon'])
        ezero=error(eps,0.)
        result=dict(behavior=competition(win(y[i][select]),win(y[j][select]),win(u[select])),
                donors=len(set(j[select].tolist())),quartets=len(set(g[select].tolist())),
                eps=avg(err),zero=avg(ezero),gain=avg(ezero-err),vsConstant=avg(error(eps,p['constant'])-err),
                donorGap=avg(abs(gap(p['donor'])-truegap)),
                natural=avg(error(y[j],p['donor'])),vsMean=avg(error(y[j],p['mean'][j])-error(y[j],p['donor'])))
        for model in ['donor','joint','difference']:
            current=error(p[model],u)
            result[model]=dict(mae=avg(current),vsJoint=avg(current-error(p['joint'],u)),
               **assessment(y[i],y[j],u,first,p['donor'],p[model],select))
        info[label]=result
        if label in ['all','low','mid','high']:
            print(label,result['behavior'],'eps',np.round(result['eps'],4),'gain',np.round(result['gain'],4))
            for k in ['joint','donor','difference']:
                print(k,round(result[k]['mae'][0],4),*[result[k][v]for v in ['strict','changes','thirdTP','thirdFP']])
    write(B/f'{tag}_score.json',info)
if __name__=='__main__':evaluate(sys.argv[1])
