"""Exploratory only, after observing Qwen: identify remaining errors with paired substitutions."""
from p4697_alignment import *
def diagnostic(tag):
    doc,z,p=get(tag)
    i,j=np.array(doc['edges']).T
    y=center(z['base'])
    u=center(z['dynamic'])
    floor=p['natural']
    g=i//8
    low=gap(y[j])<=1
    m,r,d=components(u)
    actual=np.stack([m[i],r[i],d[j],split(u)])
    predicted=np.stack([p['M'][i],p['R'][i],p['D'][j],p['joint']-p['add']])
    assert np.allclose(actual.sum(0),u)
    err=predicted-actual
    total=err.sum(0)
    norms=dot(total,total)
    def metric(x):
        return dict(projected=ratio(dot(x,total),norms,g),power=ratio(dot(x,x),norms,g))
    result=dict(error={k:metric(v)for k,v in zip('MRDI',err)})
    truthA=y[j]-means(y)[j]
    guessA=floor[j]-means(floor)[j]
    result['donorResidual']=measure(d[j],truthA,g)
    result['donorProxy']=measure(d[j],guessA,g)
    result['initialWithin']=measure(truthA,guessA,g)
    result['groupMean']=measure(m[i],means(floor)[j],g)
    cases={'forecast':p['joint'],'follow':floor[j]}
    for n,k in enumerate('MRDI'):
        cases['known'+k]=p['joint']-err[n]
    cases['knownMD']=p['joint']-err[0]-err[2]
    cases['knownMR']=p['joint']-err[0]-err[1]
    cases['knownRD']=p['joint']-err[1]-err[2]
    cases['supplyMD']=floor[j]+p['R'][i]+predicted[3]
    cases['supplyD']=p['joint']-p['D'][j]+guessA
    cases['supplyM']=p['joint']-p['M'][i]+means(floor)[j]
    result['low']={}
    for k,val in cases.items():
        d0=assessment(y[i],y[j],u,floor[i],floor[j],val,low)
        d0['mae']=ci(error(val[low],u[low]),g[low])
        result['low'][k]=d0
    # First predeclared pair, with a common margin for every model, and one weak-lead third-colour example.
    third=low&(win(y[i])!=win(y[j]))&(win(u)!=win(y[i]))&(win(u)!=win(y[j]))
    def record(n):
        def detail(x):
            ix=x.argsort()[-2:][::-1]
            return dict(ranking=[colors[k]for k in ix],top=x[ix].tolist(),rb=float(x[8]-x[2]))
        fields={'rec':y[i[n]],'don':y[j[n]],'actual':u[n],'predRec':floor[i[n]],'predDon':floor[j[n]],'predFinal':p['joint'][n]}
        return dict(edge=int(n),texts=[doc['rows'][x]['text']for x in [i[n],j[n]]],scores={k:detail(v) for k,v in fields.items()},
             actualParts=(actual[:,n,8]-actual[:,n,2]).tolist(),predParts=(predicted[:,n,8]-predicted[:,n,2]).tolist(),
             raw=z['base'][i[n],[8,2]].tolist(),rawAfter=z['dynamic'][n,[8,2]].tolist())
    result['case']=record(0)
    if np.any(third):result['third']=record(np.flatnonzero(third)[0])
    write(R/f'{tag}_error.json',result)
    print(tag,'SSE%',np.round([result['error'][k]['projected'][0]*100 for k in 'MRDI'],3))
    print('strict',[(k,v['strict'])for k,v in result['low'].items()])
    print('case',result['case']['actualParts'],result['case']['predParts'])
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:diagnostic(tag)
