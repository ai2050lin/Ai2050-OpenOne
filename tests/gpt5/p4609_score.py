"""Independent array scoring. A family is the resampling unit, not a prompt."""
from p4609_panel import *
from scipy.stats import spearmanr
import numpy as np,csv
labels=['none','right','wrong','sham','drop','swap','bias']
f=[[0,1,12,3,4,13],[6,7,14,9,10,15]]
leaf=[2,5,8,11]
def avg(a):return float(np.mean(a))
def rmse(a):return float(np.sqrt(np.mean(np.square(a))))
def rho(a,b):
    if len(a)<3 or np.std(a)<1e-9 or np.std(b)<1e-9:return None
    return float(spearmanr(a,b).statistic)
def ci(x):
    x=np.asarray(x).astype(float)
    if len(x)<2:return [avg(x),None,None,None]
    rng=np.random.default_rng(4609)
    l,h=np.quantile(rng.choice(x,(8000,len(x))).mean(1),[.025,.975])
    if len(x)<=14:
        perm=1-2*((np.arange(1<<len(x))[:,None]>>np.arange(len(x)))&1)
        p=avg(abs(perm@x)>=abs(x.sum())-1e-9)
    else:
        p=(1+int((abs(rng.choice([-1.,1.],(50000,len(x)))@x)>=abs(x.sum())-1e-9).sum()))/50001
    return [avg(x),float(l),float(h),p]
def readstage(d,small=False):
    for n,h in read(d/'done.json').items():
        if not small or (d/n).stat().st_size<200000000:assert sha(d/n)==h,n
def collect(tag,gp,ap):
    doc=read(R/(tag+'.json'));pairs=doc['pairs']
    g=R/gp;a=R/ap
    readstage(g,True);readstage(a)
    assert read(a/'inputs.json')['grad']==sha(g/'done.json')
    assert read(a/'inputs.json')['forecast']==sha(g/'predict.npz')
    q=np.load(g/'predict.npz')
    base=np.load(g/'base.npy').astype(float)
    edit=np.load(a/'edit.npz')
    after=edit['after'].astype(float)
    rec=[0,1,2,3,0,2]
    rows=[];vis=[]
    for i,pair in enumerate(pairs):
        golden=pair['gold'];z=pair['new']
        def m(x):return x[...,z]-np.delete(x,z,axis=-1).max(-1)
        b0=base[i,0].argmax(-1)
        ok=bool((b0[[0,1,3,4,6,7,9,10]]==golden).all())
        strict=bool((b0[f[0]+f[1]]==golden).all())
        for j,name in enumerate(labels):
            c=rec[j] if j<6 else 0
            b=base[i,c]
            for k in range(2):
                t=f[k];n=f[1-k];a0=t[0];y=t[-2:];w=n[-2:]
                if j==6:
                    h=b.copy();h[:,z]+=m(after[i,0,k,a0])-m(b[a0])
                else:h=after[i,j,k]
                change=m(h)-m(b)
                dist=lambda u:avg(u[y])-avg(u[w])
                flip=h.argmax(-1)!=b0
                gain=float(change[a0])
                hit=int((h[t].argmax(-1)==z).sum())
                miss=int(flip[n].sum());damage=int(flip[leaf].sum())
                v=q['metrics'][i,:,c,a0]
                A=avg(v[2,n]);drift=avg(abs(change[n]))
                probe=bool(A>=.8 and gain>=3 and drift<=.2*gain and not miss)
                r=dict(i=i,side=k,arm=name,family=pair['family'],target=pair['ab'][k]['id'],other=pair['ab'][1-k]['id'],ok=ok,strictbase=strict,original=int(b0[a0]),gold=golden,new=z,
                    learn=gain,teach=int(h[a0].argmax()==z),target6=hit,alias3=int((h[t[3:]].argmax(-1)==z).sum()),neighbor=miss,leaf=damage,
                    true=avg(change[y]),false=avg(change[w]),J=dist(change),drift=drift,protect=int(flip[n+leaf].sum()),within=int((h.argmax(-1)!=b.argmax(-1))[n+leaf].sum()),baseline=int((b.argmax(-1)!=b0)[n+leaf].sum()),
                    passed=int(hit==6 and not miss and not damage),A=A,D=avg(v[3,n]),An=avg(v[4,n]),Dn=avg(v[5,n]),probe=probe,
                    norm=float(edit['norm'][i,[0,1,2,3,1,1][j],k]) if j!=6 else None,
                    Jhs8=dist(q['hs8'][i,c,a0]),Jhs0=dist(q['hs0'][i,a0]),Jlex=dist(q['lex'][i,a0]))
                if j<4:
                    pr=q['pred'][i,c,k]
                    assert abs(pr[a0]-6)<1e-4
                    r.update(Jpred=dist(pr),grad=float(edit['align'][i,c,k]),p_true=avg(pr[y]),p_false=avg(pr[w]))
                    if j==0:
                        for cat,ix in enumerate([y,w,n[:3]]):
                            for step,u in enumerate(ix):
                                vis.append([i,k,cat,step,float(change[u]),float(pr[u]),*v[2:6,u].tolist(),float(q['hs8'][i,0,a0,u]),float(q['lex'][i,a0,u])])
                rows.append(r)
    with (R/(tag+'-directions.csv')).open('w',encoding='utf-8-sig',newline='')as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (R/(tag+'-effects.csv')).open('w',encoding='utf-8-sig',newline='')as stream:
        wr=csv.writer(stream);wr.writerow('pair side role slot actual forecast A D An Dn hs8 lex'.split());wr.writerows(vis)
    return rows,np.asarray(vis)
def controls(x):
    # Fixed calibration on 24 families; eight entirely different families for evaluation.
    y=x[:,4];tr=x[:,0]<24
    role=np.eye(3)[x[:,2].astype(int)]
    out={}
    for name,features in dict(role=[],A=[6],D=[7],AD=[6,7],name=[8,9],K=[5],hs8=[10],lex=[11]).items():
        z=np.c_[role,x[:,features]]
        pred=z@np.linalg.lstsq(z[tr],y[tr],rcond=None)[0]
        out[name]=rmse((pred-y)[~tr])
    for name,yp in [('raw',x[:,5]),('zero',y*0)]:
        out[name]=rmse((yp-y)[~tr])
    return out
def analyze(rows):
    def mat(col):
        return np.asarray([r.get(col,np.nan)for r in rows],float).reshape(32,7,2)
    ok=mat('ok')[:,0,0]>0
    out={}
    for key,sel in [('all',np.ones(32,bool)),('eligible',ok),('main',np.arange(32)<24),('external',np.arange(32)>=24)]:
        arms={}
        if not sel.any():continue
        for j,name in enumerate(labels):
            def x(col):return mat(col)[sel,j]
            u={k:int(x(k).sum()) for k in ['teach','target6','alias3','neighbor','leaf','protect','within','baseline','passed','probe']}
            u.update({k:avg(x(k))for k in ['learn','true','false','J','A','D','An','Dn','drift']})
            if j!=6:u['norm']=avg(x('norm'))
            u.update(pair=int(x('passed').all(1).sum()),bothprobe=int(x('probe').all(1).sum()),J_ci=ci(x('J').mean(1)))
            if j<4:
                u['grad']=avg(x('grad'))
                u['sign']={}
                for k in ['Jhs8','Jhs0','Jlex','Jpred']:
                    u['sign'][k]=avg((np.sign(x('J'))*np.sign(x(k))+1)/2)
                u['J_rms']=rmse(x('J')-x('Jpred'));u['zero_rms']=rmse(x('J'))
            arms[name]=u
        diffs={k:{labels[j]:ci((mat(k)[sel,1]-mat(k)[sel,j]).mean(1))for j in [0,2,3,4,5]}for k in ['J','true']}
        out[key]=dict(n=int(sel.sum()),clean=int(mat('strictbase')[sel,0,0].sum()),arms=arms,diffs=diffs)
    return out
def run():
    check_write(R,2**24)
    out={};allrows={}
    for tag,g,a in [('glm','gg1','ga1'),('qwen','qg2','qa1')]:
        rows,x=collect(tag,g,a);allrows[tag]=rows
        results=analyze(rows)
        out[tag]=dict(groups=results,control=controls(x),examples=[r for r in rows if r['probe'] and r['arm']=='none'])
        write(R/(tag+'-summary.json'),out[tag])
        print(tag,results['all']['n'],results['eligible']['n'],out[tag]['control'],flush=True)
    for group in ['all','eligible']:
        keys=[(t,k)for t in allrows for k in ['none','wrong','sham']]
        query=lambda t,k:out[t]['groups'][group]['diffs']['J'][k][-1]
        keys.sort(key=lambda u:query(*u)if query(*u)!=None else 1)
        p={};floor=0
        for i,key in enumerate(keys):
            v=query(*key)
            if v is not None:floor=max(floor,min((6-i)*v,1.))
            p['/'.join(key)]=floor if v is not None else None
        out[group+'_Holm']=p
    l,r=([v for v in rows if v['arm']=='none']for rows in allrows.values())
    assert all((a['target'],a['other'])==(b['target'],b['other']) for a,b in zip(l,r))
    out['common']=[i for i in range(32) if l[2*i]['ok'] and r[2*i]['ok']]
    out['cross_rho_all']={k:rho(*[[v[k]for v in w]for w in (l,r)])for k in ['drift','J','A','D','An','Dn','Jpred']}
    write(R/'summary.json',out)
if __name__=='__main__':run()
