"""P4702: evaluate measured bilateral swap effects with cluster resampling."""
from p4702_panel import *
import json
W=np.vstack([np.ones(N),np.random.default_rng(4702).multinomial(N,np.ones(N)/N,size=4000)])
def total(x):return W@np.asarray(x).reshape(N,-1).sum(axis=1)
def ci(x):
    assert np.isfinite(x).all()
    return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
def ratio(num,den):
    d=total(den)
    return ci(total(num)/d)if d.min()>0 else None
def dot(a,b):return (a*b).sum(-1)
def sq(a):return dot(a,a)
def winner(a):return np.argmax(a,-1)
def gates(a,rec,picked):
    cal=winner(a['cal']);seen=winner(a['base'][rec])
    left=cal[rec//64*3];right=cal[rec//64*3+2]
    own=np.where(picked,left,right);opp=np.where(picked,right,left)
    ok=own!=opp
    def block(sel):
        t=sel&ok
        return dict(n=int(t.sum()),hit=int((t&(seen==own)).sum()),miss=int((t&(seen==opp)).sum()),
          adv=ratio(t*((seen==own).astype(int)-(seen==opp)),t))
    g={'experiment':block(picked),'ref':block(~picked),'both':block(ok)}
    g['pass']=all(g[k]['adv']is not None and g[k]['adv'][1]>0 for k in ('experiment','ref'))
    return g
def cell(a,which):
    i=a['rec'][which]
    x=center(a['base'][i].astype(float));t=center(a['base'][i^2].astype(float))
    alt=center(a['base'][i^1].astype(float))
    picked=np.isin(i//2%4,[0,3]);gate=gates(a,i,picked)
    v={k:center(r[which].astype(float))for k,r in a.items()if k not in ('base','rec','cal','donor')}
    d=t-x
    e=total(sq(d))
    p={k:total(dot(r-x,d))/e for k,r in v.items()}
    def change(k):return ci(1-total(sq(v[k]-t))/e)
    same=ci(p['turn6']-p['keep6']);paired=ci(p['turnPair']-p['keepPair'])
    result=dict(n=len(i),gate=gate,p={k:ci(z)for k,z in p.items()},order=same,orderPaired=paired,
       orderLift=ci(p['turnPair']-p['keepPair']-p['turn6']+p['keep6']),flip6=change('flip6'))
    for key,target in [('keep',x),('turn',t),('other',alt)]:
        n=v['otherName'if key=='other'else 'name'];s=v[key+'6'] if key!='other' else v['otherSix']
        z=v[key+'Pair']
        en=total(sq(s-target));ez=total(sq(z-target));ex=total(sq(n-target))
        inter=z-n-s+x
        delta=ci(1-ez/en)
        row=dict(sixError=float(np.sqrt(sq(s-target).mean()/11)),pairError=float(np.sqrt(sq(z-target).mean()/11)),
            gainVsSix=delta,gainVsName=ci(1-ez/ex),interaction=ci(total(sq(inter))/e),
            sixHits=int((winner(s)==winner(target)).sum()),pairHits=int((winner(z)==winner(target)).sum()))
        if key!='other':
            ew=total(sq(v[key+'Wrong']-target))
            row.update(vsWrong=ci((ew-ez)/en),wrongError=float(np.sqrt(sq(v[key+'Wrong']-target).mean()/11)))
            row['pass']=delta[1]>0 and row['vsWrong'][1]>0
        if key!='keep':
            base=total(sq(target-x))
            row.update(transfer={name:ci(1-total(sq(z0-target))/base)for name,z0 in zip(['name','six','pair'],[n,s,z])})
        result[key]=row
    result['rescue']={k:ci(1-total(sq(v[k]-x))/total(sq(v['mid']-x)))for k in ('restoreName','restoreSix','replay')}
    result['midPower']=ci(total(sq(v['mid']-x))/e)
    return result
def cross(a):
    rec=a['rec'];f=rec//2%32
    masks={'all':f>=0}
    for r in range(2):
        masks[str(r)]=f//16==r
        for d in range(2):
            for o in range(2):
                masks[f'{r}{d}{o}']=f//4==r*4+d*2+o
    result={k:cell(a,m)for k,m in masks.items()}
    # Relative order and distance for whichever object the original prompt selected.
    order=(f//4%2)^(~np.isin(f%4,[0,3])).astype(int);far=f//8%2
    base=center(a['base'].astype(float));d=base[rec^2]-base[rec]
    num=dot(center(a['turn6'].astype(float))-center(a['keep6'].astype(float)),d)
    den=sq(d)
    result['effects']={}
    for r in (0,1,2):
        subset=np.ones(len(f),bool)if r==2 else f//16==r
        estimates=[]
        for k in range(4):
            m=subset&(2*far+order==k)
            estimates.append(total(num[m])/total(den[m]))
        nf,ns,ff,fs=estimates
        result['effects'][str(r)]={k:ci(z)for k,z in dict(nearFirst=nf,nearSecond=ns,farFirst=ff,farSecond=fs,
            equal=nf-fs,delayFirst=ff-nf,delaySecond=fs-ns,orderNear=nf-ns,orderFar=ff-fs,
            interaction=(ff-nf)-(fs-ns)).items()}
    return result
def forecast(tag,a):
    root=R/tag[0]
    f=read(root/'forecast.json')
    for k,v in f['files'].items():assert sha(root/k)==v
    d=dict(np.load(root/'pred.npz'));x=d.pop('source')
    inp=np.load(root/'inputs.npz');src=inp['ix'][-N*32:]
    assert (src>=N*64).all() and not np.isin(src^2,inp['ix']).any()
    y=center(a['donor'][src^2].astype(float)-a['base'][src^2])
    d['zero']=np.zeros_like(x)
    def measure(mask):
        u=x[mask];target=y[mask]
        norm=sq(u)
        def scale(z):return dot(u,z)/np.maximum(norm,1.e-15)
        g=scale(target)
        turn=target-u*g[:,None]
        e=total(sq(target));eu=total(sq(turn));eg=e-eu
        result={'oracle':ci(eg/e),'energy':ci(e/total(norm)), 'g':np.quantile(g,[.1,.5,.9]).tolist()}
        low,hi=np.triu_indices(11,1)
        errors={}
        for k,v in d.items():
            z=v[mask];alpha=scale(z);b=z-alpha[:,None]*u
            se=sq(target-z);err=total(se);errors[k]=err
            p=total(sq(b-turn));amp=total(norm*(alpha-g)**2)
            assert np.allclose(amp+p,err,atol=1e-5)
            acc=((target[:,low]-target[:,hi])*(z[:,low]-z[:,hi]))>0
            result[k]=dict(R=ci(1-err/e),rmse=float(np.sqrt(se.mean()/11)),gainMAE=float(np.abs(g-alpha).mean()),
                amplitudeR=ci(1-amp/eg),directionR=ci(1-p/eu),sign=float(acc.mean()))
        for layer in ('8','14'):
            key='joint'+layer
            result[key]['improvement']={k:ci((errors[k]-errors[key])/e)for k in ('zero','fixed','frame','surface','scale'+layer)}
            result[key]['pass']=all(z[1]>0 for z in result[key]['improvement'].values())
        return result
    return {k:measure(m)for k,m in [('all',src>=0),('space',src//32%2==0),('size',src//32%2==1)]}
def score(tag):
    root=R/tag[0]
    for k,v in read(root/'done.json').items():assert sha(root/k)==v
    a=dict(np.load(root/'arms.npz'));rows=read(R/f'{tag}.json')['rows']
    st=cross(a);pre=forecast(tag,a)
    write(R/f'{tag}_stats.json',st);write(R/f'{tag}_forecast.json',pre)
    y=st['all']
    print(tag,'gates',[(k,st[k]['gate']['pass'])for k in st if k!='effects'])
    print('projection and paired',*(np.round(st[k]['order'],3)for k in ('all','0','1')), np.round(y['orderPaired'],3))
    print('rescue',y['rescue'])
    for k in ('keep','turn','other'):
        print(k,np.round(y[k]['gainVsSix'],4),np.round(y[k].get('vsWrong',[]),4),y[k].get('pass'))
    p=pre['all']
    for k in ('fixed','frame','surface','blind8','blind14','scale8','scale14','joint8','joint14'):
        print(k,np.round(p[k]['R'],4),round(p[k]['directionR'][0],4),p[k].get('pass',''))
    return a,rows
def cases(tag,a,rows):
    rec=a['rec'];cal=winner(a['cal'])
    path=R/f'{tag}_cases.jsonl'
    with path.open('w',encoding='utf8')as fh:
        for j,i in enumerate(rec):
            r=rows[i]
            win={k:colors[winner(v[j])]for k,v in a.items()if k not in ('base','rec','cal','donor')}
            fh.write(json.dumps(dict(model=tag,row=int(i),f=r['frame'],text=r['text'],chosen=r['chosen'],word=r['word'],
              cal=[colors[u]for u in cal[i//64*3:i//64*3+3]],natural=[colors[winner(a['base'][i^m])] for m in (0,2,8,10,1)],arms=win))+'\n')
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:cases(tag,*score(tag))
