"""P4737 endpoint analysis; no training or calibration on test outputs."""
from p4737_forecast import *
import json
def sq(z):return (z*z).sum(-1)
def ratio(a,b):return float(a.sum()/b.sum())if b.sum()>0 else None
def pct(a,b):return 1-ratio(a,b)if b.sum()>0 else None
def dmean(x):return float(np.mean(x))
def four(A,B,D):
    inter=D-A-B
    return dict(area=dmean(sq(inter)),rms=float(np.sqrt(sq(inter).mean()/11)),fraction=ratio(sq(inter),sq(A)+sq(B)),cos=ratio((A*B).sum(-1),sq(A)**.5*sq(B)**.5),a=dmean(sq(A)),b=dmean(sq(B)),joint=dmean(sq(D)))
def ci(x):
    z=x[:576].reshape(288,2).mean(1)
    boot=np.random.default_rng(4737).integers(288,size=(10000,288))
    return [dmean(z)]+np.quantile(z[boot].mean(1),[.025/12,1-.025/12]).tolist()
def measure(tag):
    d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows']
    for k,v in read(R/'seal.json').items():assert sha(ROOT/k)==v
    for k,v in read(d/'done.json').items():assert sha(d/k)==v
    assert read(d/'forecast.json')['sha']==sha(d/'forecast.npz') and (d/'forecast.npz').stat().st_mtime<(d/'map.npz').stat().st_mtime
    chk=read(d/'audit.json');m=read(d/'meta.json');j=m['unit']
    f=np.load(d/'forecast.npz');p=np.load(d/'project.npz')
    s=np.load(d/'scores.npz');u=np.load(d/'map.npz');a=read(d/'arms.json');g=u['g'].astype(float)
    n=len(rows);ix=np.arange(n);test=ix<576
    L=s['logits'].astype(float);top=s['tokens'][:,:,0];win=L.argmax(-1)
    assert L.shape==(len(a),580,11)and np.isfinite(L).all()and np.isfinite(s['kl']).all()
    gold=np.array([r['gold']for r in rows])
    ok=(win[0]==gold)&(np.sort(L[0])[:,-1]>np.sort(L[0])[:,-2])
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    first=top[0]==np.array([doc['cols'][h][0]for h in gold])
    groups=np.r_[ok[:576].reshape(288,2).all(1).repeat(2),[False]*4]
    x={k:center(L[l]-L[1]) for l,k in enumerate(a)}
    E={k:sq(v-x['natural']) for k,v in x.items()}
    y=g[:,:,3+j];raw=u['T'].astype(float);z=u['z'].astype(float)
    Up={k:(y[l]-y[0])**2 for l,k in enumerate(u['names'])}
    near=abs(y[0])<=m['near']
    T=raw[:,0];canc=1-abs(T.sum(0))/abs(T).sum(0);rev=T[0]*T.sum(0)<0
    chk['sign']=float((y[0]*T.sum(0)<0).any())
    chk['project']=float(abs(raw[0,0]-raw[0,2]).max())
    chk['perp']=float(abs(raw[0,1]-raw[0,3]).max())
    chk['activation2']=float(abs(g[:,:,j]/(1+np.exp(-g[:,:,j]))*y-z[:,:,j]).max())
    h=old36/tag;oldL=np.load(h/'scores.npz')['logits'].astype(float);oldA=read(h/'arms.json')
    for k,l in zip(['natural','NR','P','R','PR','mP','zero'],['natural','NR','axis','perp','whole','minusAxis','zero']):
        chk['old_'+k]=float(abs(L[a.index(k),576:]-oldL[oldA.index(l),[8,292,961,962]]).max())
    assert max(chk.values())<.01,chk
    O={k:center(oldL[oldA.index(l),:960]-oldL[1,:960])for k,l in zip(['P','R','PR'],['axis','perp','whole'])}
    oldfour=four(O['P'],O['R'],O['PR'])
    def net(k):return sq(x['late_PR_'+k]-x['PR'])-sq(x['PR_'+k]-x['PR'])
    contrasts=dict(axis=Up['S']-Up['P'],colour=E['P']-E['S'],buffer=net('G')-net('C'),risk=E['raw']-E['safe'])
    ans=dict(tag=tag,checks=chk,old=oldfour,primary={k:ci(v)for k,v in contrasts.items()},sets={})
    names=['T','G','TG','C'];late=np.load(d/'late.npz')['W'].astype(float)
    Y=train(tag)[0];track=['NR','P','R','PR','S','PS','mP','mS','mR','mPR','PmS','mPS','mPmS']
    sets=dict(all=test,near=test&near,far=test&~near,both=groups,first=test&(ix%2==0),second=test&(ix%2==1),added=np.array([r['source']=='p4737_material'for r in rows]))
    hold=~f['keep'];assert hold[:576].sum()==144
    err=top!=top[0];cut=err[a.index('zero')]
    w=win!=win[0]
    other=L.copy();other[:,ix,win[0]]=-np.inf
    runnerUp=other.argmax(-1)
    for lab,b in sets.items():
        if not b.any():continue
        def count(z):return int(z[b].sum())
        def mean(z):return dmean(z[b])
        r=dict(n=int(b.sum()),near=count(near),skip=count(hold),correct=count(ok),first=count(first),reverse=count(rev),cancel=mean(canc),energy=ratio(p['alpha'][b]**2,p['norm'][b]**2),
               real=four(x['P'][b],x['R'][b],x['PR'][b]),equal=four(x['P'][b],x['S'][b],x['PS'][b]),
               negative=four(x['mP'][b],x['mS'][b],x['mPmS'][b]),group={},arms={},forecast={})
        for l,k in enumerate(a):
            v=dict(E=mean(E[k]),firstChanged=count(err[l]),winner=count(w[l]),runner=count(runnerUp[l]!=runnerUp[0]),saved=count(cut&~err[l]),hurt=count(~cut&err[l]),KL=mean(s['kl'][l]))
            if k in Up:
                v.update(Up=mean(Up[k]),upGain=pct(Up[k][b],Up['NR'][b]),gain=pct(E[k][b],E['NR'][b]),flip=count(y[l]*y[0]<0),amp=mean(sq(x[k])))
            else:v.update(gain=pct(E[k][b],E['zero'][b]))
            r['arms'][k]=v
        r['odd']={}
        for l,k in [('P','mP'),('S','mS'),('R','mR')]+[('rand'+str(t),'reverse'+str(t))for t in range(4)]:
            even=(x[l]+x[k])/2;odd=(x[l]-x[k])/2
            r['odd'][l]=dict(odd=mean(sq(odd)),even=mean(sq(even)),along=ratio((odd[b]*x['natural'][b]).sum(-1),sq(x['natural'][b])))
        for l,k in enumerate(names):
            ac=x['PR_'+k]-x['PR'];cl=x['late_PR_'+k]-x['PR']
            diff=late[:,l+1]-late[:,0]
            r['group'][k]=dict(free=mean(sq(ac)),lock=mean(sq(cl)),net=mean(net(k)),ratio=pct(sq(ac[b]),sq(cl[b])),benefit=count(net(k)>0),
                    mlpRMS=np.sqrt(sq(diff[:,b]).mean(1)).tolist(),
                    changes={m:mean(sq(x[m+'_'+k]-x[m]))for m in ['P','R','PR','S','PS']},
                    realI=four(x['P_'+k][b],x['R_'+k][b],x['PR_'+k][b])['area'],
                    equalI=four(x['P_'+k][b],x['S_'+k][b],x['PS_'+k][b])['area'])
        r['TG']=four((x['PR_T']-x['PR'])[b],(x['PR_G']-x['PR'])[b],(x['PR_TG']-x['PR'])[b])
        for k in ['p0','p8','p14']:
            v=f[k];pred=v[:,25:29]
            def skill(d,t,prior):return pct((d[b]-t[b])**2,(t[b]-prior)**2)
            def auc(t,d):
                q=d[b&t][:,None];w=d[b&~t][None,:]
                return float(((q>w)+.5*(q==w)).mean())if q.size*w.size else None
            r['forecast'][k]=dict(upSign=mean(y[0]*v[:,1]>0),up=skill(v[:,1],y[0],Y[:,1].mean()),
                  nearAUC=auc(near,v[:,24]),flipAUC=auc(rev,v[:,30]),cancel=skill(v[:,29],canc,Y[:,29].mean()),
                  fromParts=skill(1-abs(pred.sum(1))/np.maximum(abs(pred).sum(1),1e-12),canc,Y[:,29].mean()),
                  rawSign=mean(pred.sum(1)*y[0]>0))
        ans['sets'][lab]=r
    np.savez(R/f'{tag}_end.npz',E=np.stack(list(E.values())),raw=T,near=near,rev=rev,cancel=canc,qualified=groups,correct=ok,**contrasts)
    write(R/f'{tag}_results.json',ans)
    print(tag,ans['primary'],max(chk.values()),flush=True)
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8')as fp:
        for i,row in enumerate(rows):
            out=dict(model=tag,row=i,text=row['text'],object=row['name'],gold=vocab[row['gold']],last=len(row['ids'])-1,N=row['N'],R=row['R'],first=tok.decode([int(top[0,i])]),near=bool(near[i]),cancel=float(canc[i]),pred=f['p14'][i].tolist(),dose=float(f['safe'][i]),result={})
            for l,k in enumerate(a):
                out['result'][k]=[int(top[l,i]),vocab[win[l,i]],vocab[runnerUp[l,i]],float(E[k][i]),float(s['kl'][l,i]),float(y[l,i]) if k in Up else None]
            print(json.dumps(out,ensure_ascii=False,separators=(',',':')),file=fp)
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:measure(k)
