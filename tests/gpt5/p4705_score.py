"""Signed response, dose consistency, prediction and three-slot permutation scores."""
from p4705_predict import *
import json
W=np.vstack((np.ones(32),np.random.default_rng(4705).multinomial(32,np.ones(32)/32,4000)))
def total(a):return W@np.asarray(a).reshape(32,-1).sum(1)
def ci(a):
    assert np.isfinite(a).all()
    return [float(a[0]),*np.quantile(a[1:],[.025,.975]).tolist()]
def dot(a,b):return (a*b).sum(-1)
def sq(x):return dot(x,x)
def mean(a):return ci(total(a)/a.size)
def ratio(a,b):return ci(total(a)/total(b))
def derivative(a,key,j=1):
    m=center(a[key+'m'+str(j)])
    p=center(a[key+'p'+str(j)])
    return (p-m)/(.2 if j==1 else .5)
def binary(a,cal,rows):
    i=np.arange(n);pick=np.array([r['chosen'] for r in rows])
    single=cal.argmax(1)
    expected=single[i//16*3+2*(~pick)]
    other=expected[i^1]
    valid=expected!=other
    guess=a['natural'].argmax(1)
    correct=guess==expected
    gate={}
    for key,z in [('experimental',pick),('reference',~pick)]:
        m=z&valid
        gate[key]=dict(n=int(m.sum()),right=int((correct&m).sum()),wrong=int(((guess==other)&m).sum()),
                       net=ratio((correct.astype(int)-(guess==other))*m,m))
    gate['passed']=bool(all(gate[k]['net'][1]>0 for k in ['experimental','reference']))
    base=center(a['base']);d=center(a['goal'])-base
    e=total(sq(d));parts={};p={}
    ok=valid&correct&correct[i^1]
    for key in 'SUWRT':
        j=derivative(a,key);pj=dot(j,d)
        p[key]=total(pj)/e
        odd=center(a[key+'p1'])-center(a[key+'m1'])
        even=center(a[key+'p1'])+center(a[key+'m1'])-2*base
        parts[key]=dict(projection=ci(p[key]),rms=ci(np.sqrt(total(sq(j))/e)),
            cosine=ci(total(pj)/np.sqrt(total(sq(j))*e)),positive=int((pj>0).sum()),
            qualified=int((ok&(pj>0)).sum()),evenOdd=ci(np.sqrt(total(sq(even))/total(sq(odd)))))
        if key in 'SU':
            large=derivative(a,key,2)
            parts[key].update(large=ratio(dot(large,d),sq(d)),drift=ci(np.sqrt(total(sq(large-j))/total(sq(j)))))
    diff={k:ci(p['S']-z)for k,z in [('U',p['U']),('W',p['W']),('random',(p['R']+p['T'])/2)]}
    return dict(parts=parts,gates=gate,qualified=int(ok.sum()),den=float(e[0]),diff=diff,
                passed=bool(gate['passed']and parts['S']['projection'][1]>0 and min(v[1]for v in diff.values())>0))
def energyfit(train,test,y):
    def feat(a):return np.sqrt(np.sum(a['trace'][:,:,:3].astype(float)**2,0))
    x,z=feat(train),feat(test)
    mu=x.mean(0);sd=x.std(0)
    X=(x-mu)/sd;Z=(z-mu)/sd
    return y.mean(0)+Z@np.linalg.solve(X.T@X+.05*np.eye(3),X.T@(y-y.mean(0)))
def predict(tag,test,rows):
    root=R/tag[0]
    a=dict(np.load(root/'pred.npz'))
    y=response(test)
    train=dict(np.load(root/'train.npz'))
    a['energy']=energyfit(train,test,response(train))
    olda=np.load(prev04/tag[0]/'arms.npz')
    out={}
    for label,span in [('S',slice(0,11)),('U',slice(11,22)),('gS',slice(22,23)),('gU',slice(23,24)),('d',slice(24,35))]:
        z=y[:,span]
        candidates={k:v[:,span]for k,v in a.items()}
        if label in ['S','U']:
            candidates['copyGoal']=y[:,24:]
            j=[r['index']-1024 for r in rows]
            candidates['copyOld']=center(olda['F100'if label=='S'else 'F001'][j])-center(olda['F000'][j])
        den=total(sq(candidates['mean']-z))
        def score(p):return 1-total(sq(z-p))/den
        vals={k:score(v)for k,v in candidates.items()}
        gains={}
        for k in ['h8','h14']:
            rel={x:ci(vals[k]-vals[x])for x in ['frame','h0','energy','zero']}
            gains[k]=dict(**rel,passed=bool(vals[k][0]>0 and min(rel[x][1]for x in ('frame','h0'))>0))
        sign={k:int(((v>0)==(z>0)).sum())for k,v in candidates.items()}
        out[label]=dict(scores={k:ci(u)for k,u in vals.items()},gains=gains,sign=sign,den=float(den[0]))
    return out

labels=['literal','meaning','letter','null']
def cycle(a,cal):
    ref=cal.argmax(1).reshape(32,3)
    group=(np.arange(288)//9);slot=np.arange(288)%3
    want=ref[group,slot]
    nxt=ref[group,(slot+1)%3]
    prv=ref[group,(slot+2)%3]
    can=((want!=nxt)|(want!=prv))
    buf={};n0=total(can)
    for mode,key in enumerate(labels):
        ids=np.where(np.arange(1152)//9%4==mode)[0]
        z={k:center(v[ids]) for k,v in a.items()}
        hit=z['natural'].argmax(1)
        b=total(((hit==want).astype(float)-.5*(hit==prv)-.5*(hit==nxt))*can)/n0
        u=z['V']-z['inv']
        t=z['goal']-z['back']
        c=total(dot(u,t))/len(u)
        co=c*len(u)/np.sqrt(total(sq(u))*total(sq(t)))
        correct=total((dot(u,t)>0).astype(float))/len(u)
        def r(k,target):return ci(1-total(sq(z[k]-z[target]))/total(sq(z[target]-z['base'])))
        def rel(a1,a2,b1,b2):return ci(np.sqrt(total(sq(z[a1]-z[a2]))/total(sq(z[b1]-z[b2]))))
        buf[key]=dict(behavior=b,C=c,cosine=co,positive=correct,n=int(can.sum()),hits=int(((hit==want)&can).sum()),
           step=r('V','goal'),rev=r('inv','back'),key=r('K','back'),
           prePair=rel('KV','base','V','base'),preK=rel('K','inv','inv','base'),
           postPair=rel('postPair','base','V','base'),postK=rel('postK','inv','inv','base'))
    ans={}
    for key,v in buf.items():
        w={k:ci(v[k]-buf['null'][k])for k in ['behavior','C','cosine']}
        p={k:ci(y)if isinstance(y,np.ndarray)else y for k,y in v.items()}
        p.update(against=w,passed=bool(key!='null'and min(min(p[k][1],w[k][1])for k in ('behavior','C'))>0))
        ans[key]=p
    return ans
def output(tag):
    doc=read(R/f'{tag}.json')
    root=R/tag[0]
    cal=np.load(prev02/tag[0]/'arms.npz')['cal'][96:]
    test=dict(np.load(root/'test.npz'))
    tri=dict(np.load(root/'three.npz'))
    b=binary(test,cal,doc['rows'][512:])
    p=predict(tag,test,doc['rows'][512:])
    c=cycle(tri,cal)
    write(R/f'{tag}_stats.json',dict(binary=b,pred=p,cycle=c))
    print(tag,'binary',b['gates'],b['passed'],b['den'])
    for k,v in b['parts'].items():print(k,np.round(v['projection'],4),v['positive'],'rms',round(v['rms'][0],4),'large',v.get('large',[None])[0])
    for k,v in p.items():print(k,[(key,round(v['scores'][key][0],4))for key in ('frame','h0','h8','h14','energy')],v['gains']['h8']['passed'],v['gains']['h14']['passed'])
    for k,v in c.items():print(k,v['passed'],np.round([v[q][0]for q in ('behavior','C','cosine','step','rev','prePair','preK')],4))
    g=response(test);pre=np.load(root/'pred.npz')['h14']
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8')as f:
        for i,r in enumerate(doc['rows'][512:]):
            f.write(json.dumps(dict(track='test',model=tag,id=i,old=r['index'],prompt=r['text'],control=doc['rows'][512+(i^1)]['text'],
               winner=colors[test['base'][i].argmax()],goal=colors[test['goal'][i].argmax()],
               slope=g[i,:11].tolist(),forecast=pre[i,:11].tolist(),gain=g[i,22],predicted_gain=pre[i,22]))+'\n')
        for i,r in enumerate(doc['three']):
            z=lambda k:center(tri[k][i])
            f.write(json.dumps(dict(track='three',model=tag,id=i,prompt=r['text'],condition=labels[r['mode']],slot=r['slot'],
              winner={k:colors[y[i].argmax()] for k,y in tri.items()},C=float(dot(z('V')-z('inv'),z('goal')-z('back')))))+'\n')
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:output(tag)
