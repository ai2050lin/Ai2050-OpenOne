"""Separate natural, additive, interaction and causal-window tests. Recompute sorted endpoints from raw scores."""
from p4697_alignment import *
def gain(y,p,q,g):return ci(error(y,q)-error(y,p),g)
def stats(tag):
    choice=read(R/(tag+'_choice.json'))
    assert select(tag)['selection']==choice['selection']
    doc,z,p=get(tag)
    i,j=np.array(doc['edges']).T
    a=center(z['base']);u=center(z['dynamic'])
    g=i//8;h=np.arange(len(a))//8
    ids=np.arange(len(a))//4%2
    y=u-a[i];real=components(u)
    truth=u-split(u)
    scale=dot(y,y)
    scores=dict()
    natural={}
    for k in ['prior','h0natural','h4natural','h8natural','h14natural','oldNatural','plainnatural','natural']:
        v=p[k]
        natural[k]=dict(mae=ci(error(a,v),h),correct=int(sum(win(v)==win(a))),gap=ci(abs(gap(v)-gap(a)),h),
            vs= gain(a,p['natural'],v,h),byframe=[ci(error(a[ids==f],v[ids==f]),h[ids==f])for f in [0,1]])
    scores['natural']=natural
    scores['rawGap']=dict(real=ci(gap(a),h),estimate=ci(gap(p['natural']),h))
    for k,l in [('main',''),('h0','h0'),('h4','h4'),('h8','h8'),('h14','h14'),('plain','plain')]:
        d={}
        for v,t in zip(['M','R','D'],real):
            d[v]=measure(t,p[l+v],h)
        d['add']=measure(truth,p[l+'add'],g)
        d['oldGain']=gain(truth,p[l+'add'],p['oldAdd'],g)
        scores[k]=d
    scores['oldAdd']=measure(truth,p['oldAdd'],g)
    scores['interaction']=measure(split(u),p['joint']-p['add'],g)
    scores['roles']=dict(M=ci(error(real[0],0),h),R=ci(error(real[1],0),h),D=ci(error(real[2],0),h))
    selected,hold=masks(i)
    sel=choice['selection']
    for label,take in [('test',hold),('complete',g>=0)]:
        d={}
        for k in ['early','mid','pre','A','B']+windows:
            x=center(z[k])-a[i]
            d[k]=compare(x[take],y[take],g[take])
            d[k]['flips']=int(sum(win(z[k][take])!=win(a[i][take])))
            if k in windows:
                plus,minus,wrong=[center(z[k+suffix])-a[i] for suffix in ['plus','minus','wrong']]
                odd=(plus-minus)/2
                target=center(z[sel])-a[i]
                def rel(v):return ratio(v[take],scale[take],g[take])
                d[k].update(vs=rel(dot(y-x,y-x)-dot(y-target,y-target)),
                            matched=rel(dot(y,plus)),wrong=rel(dot(y,wrong)),
                            specific=rel(dot(y,plus-wrong)),odd=rel(dot(y,odd)),
                            even=rel(dot(y,(plus+minus)/2)),amplitude=ci(error(odd[take],0),g[take]))
        scores[label]=d
    scores['lens']=[dict(depth=k+15,mae=ci(error(a,center(row)),h),hit=int(sum(win(a)==win(row))))for k,row in enumerate(z['lens'])]
    low=gap(a[j])<=1;predlow=gap(p['natural'][j])<=1
    scores['lowCounts']=[int(sum(v)//3)for v in (low,predlow&low,predlow&~low)]
    for label,m in [('all',g>=0),('low',low),('called',predlow),('high',gap(a[j])>3),('first',i%8<4),('second',i%8>=4)]:
        d={'counts':competition(win(a[i][m]),win(a[j][m]),win(u[m]))}
        initial=p['natural'][i];supply=p['natural'][j]
        def event(first,second,final):
            ev=assessment(a[i],a[j],u,first,second,final,m)
            ev['mae']=ci(error(final[m],u[m]),g[m])
            return ev
        for k in ['donor','oldAdd','oldJoint','add','joint','plainJoint']:
            d[k]=event(initial,supply,p[k])
        d['legacy']=event(p['oldNatural'][i],p['oldNatural'][j],p['oldJoint'])
        d['plain']=event(p['plainnatural'][i],p['plainnatural'][j],p['plainJoint'])
        # Explicitly post-hoc diagnostics, unavailable at inference.
        for k,v in [('observedI',p['add']+split(u)),('observedAdd',truth+p['joint']-p['add']),('observedAll',u)]:
            d[k]=event(initial,supply,v)
        d['observedInitial']=event(a[i],a[j],p['joint'])
        d['observedInitialAdd']=event(a[i],a[j],truth+p['joint']-p['add'])
        scores[label]=d
    return scores
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:
        d=stats(tag)
        write(R/(tag+'_stats.json'),d)
        print(tag,[(k,v['correct'],round(v['mae'][0],4))for k,v in d['natural'].items()])
        print('gain vs old',d['main']['oldGain'])
        print('window',[(k,round(v['recovery'][0],4))for k,v in d['test'].items()])
        print(d['low']['counts'],[(k,d['low'][k]['strict'],d['low'][k]['thirdTP'],d['low'][k]['thirdFP'])for k in ['donor','add','joint']])
