from p4657_predict import *
import csv
panels=['daily','plant','legacy']
o=read(B/'meta.json')['test'];n=len(o)
groups=np.array([a['group']for a in o])
pop=np.array([a['panel']for a in o]);gold=np.array([a['gold']for a in o])
pair=np.arange(n)^1
def cen(x):return x-x.mean(-1,keepdims=True)
def sq(x):return np.mean(x*x,-1)
def blue(x):return x[...,1]-np.delete(x,1,axis=-1).max(-1)
def y2(tg):return np.load(B/(tg[0]+'2/y.npy')).astype(float)
def ok(y):
    good=(y[0].argmax(-1)==gold[:,None]).all((0,2))
    return good & good[pair]
def boot(mask):
    cats=np.unique(groups[mask]);c=len(cats)
    z=(groups[None,:]==cats[:,None])&mask[None,:]
    w=z/z.sum(1,keepdims=True)
    return np.r_[np.ones((1,c)),np.random.default_rng(4657).multinomial(c,[1/c]*c,5000)]@w/c
def estimate(W,lst):
    # Entries are numerator and denominator separately, to bootstrap the ratio.
    def fill(x):return np.broadcast_to(x,(n,))
    a=W@np.stack([np.stack([fill(i),fill(j)])for i,j in lst.values()]).reshape(-1,n).T
    assert (a[:,1::2]>1e-20).all()
    v=a[:,::2]/a[:,1::2]
    return dict(zip(lst,np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T.tolist()))
def pieces(A,Ba):
    aa,ba,ab,bb=A,Ba,Ba[pair],A[pair]
    u=(ba+bb-aa-ab)/4;v=(ab+bb-aa-ba)/4;w=(aa+bb-ba-ab)/4
    h=[sq(x)for x in (u,v,w)]
    den=sq(bb-aa)
    return dict(name=(h[0],sum(h)),tail=(h[1],sum(h)),inter=(h[2],sum(h)),
        add=(den-sq(bb-ba-ab+aa),den),onlyName=(den-sq(bb-ba),den),onlyTail=(den-sq(bb-ab),den))
def report(tg):
    check_write(B,256<<20)
    a=B/(tg[0]+'2');b=B/(tg[0]+'3')
    for p in [a,b]:
        for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    y=y2(tg);valid=np.load(a/'valid.npy')
    spec=read(b/'spec.json')
    resp=np.load(b/'scores.npy').astype(float)
    vals=np.load(b/'components.npz')
    obs,mix,pred,d=[vals[k].astype(float)for k in ['r','mix','pred','delta']]
    strict=ok(y);both=ok(y2('qwen'))&ok(y2('glm'))
    stats={};rows=[]
    for j in [0,1]:
        r=obs[j];D=(r-r[pair])/2
        er=sq(r);dk=sq(D)
        dr=cen(y[:,j,:,1]-y[:,j,:,0])
        tests={'residual':(er,sq(d[j])),'Dshare':(dk,er),
            'aliasCos':((unit(r)*unit(obs[1-j])).sum(-1),1),
            'Dcos':((unit(D)*unit(obs[1-j]-obs[1-j,pair])).sum(-1),1)}
        for name,z in zip(models,pred[:,j]):
            tests['fit_'+name]=(er-sq(r-z),er)
            tests['diff_'+name]=(dk-sq(D-(z-z[pair])/2),dk)
        for base in ['form','E','name','tail']:
            for z in ['fit_','diff_']:
                tests[z+'vs_'+base]=(tests[z+'joint'][0]-tests[z+base][0],tests[z+'joint'][1])
        paths={p+'_'+k:v for p,A,Ba in [('r',r,mix[j]),('y',*dr)]for k,v in pieces(A,Ba).items()}
        sc=resp[:,j]
        losses=dict(zip(spec,sq(cen(sc-sc[0]))))
        for prefix,errors in [('',losses),('blue_',dict(zip(spec,(blue(sc)-blue(sc[0]))**2)))]:
            for k,z in errors.items():
                den=errors['pairErase'if k.startswith('pair')else 'erase']
                obj=paths if k in ['nameSwap','tailSwap'] else tests
                obj[prefix+k]=(den-z,den)
            for k in ['wrong','matched','random','peers','calibration']:
                tests[prefix+'vs_'+k]=(errors[k]-errors['alias'],errors['erase'])
            tests[prefix+'Dgain']=(errors['pairWrong']-errors['pairAlias'],errors['pairErase'])
            tests[prefix+'eraseMSE']=(errors['erase'],1)
            tests[prefix+'DeraseMSE']=(errors['pairErase'],1)
        for k,ys in zip(spec,sc):
            tests['flip_'+k]=((ys.argmax(-1)!=sc[0].argmax(-1)).astype(float),1)
        for i,h in enumerate(o):
            row=dict(model=tg,index=i,side=j,name=h['names'][j],aliasName=h['names'][1-j],wrongName=o[i^1]['names'][1-j],group=h['group'],panel=h['panel'],
                gold=colors[h['gold']],typical=colors[y[0,j,i,0].argmax()],usual=colors[sc[0,i].argmax()],strict=int(strict[i]),both=int(both[i]),
                valid=int(valid[j,i]),residual=er[i]/sq(d[j,i]),Dshare=dk[i]/er[i])
            for k,v in losses.items():
                if valid[j,i]or k not in ('nameSwap','tailSwap'):row[k]=v[i]
            rows.append(row)
        for panel in panels:
            for label,mask in [('all',pop==panel),('strict',(pop==panel)&strict),('both',(pop==panel)&both)]:
                if not mask.any():continue
                ms=mask&valid[j]
                w=boot(mask)
                out=estimate(w,tests)
                if ms.any():out.update(estimate(boot(ms),paths))
                stats[f'{panel}_{j}_{label}']=dict(n=int(mask.sum()),positions=int(ms.sum()),groups=len(set(groups[mask])),posgroups=len(set(groups[ms])),
                    natural=int((y[0,j,mask].argmax(-1)==gold[mask,None]).sum()),metrics=out)
    write(B/(tg+'_stats.json'),stats)
    with (B/(tg+'_items.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in rows for k in a)));w.writeheader();w.writerows(rows)
    print(tg,[(p,int(sum((pop==p)&strict)),int(sum((pop==p)&both)))for p in panels])
if __name__=='__main__':
    for tg in sys.argv[1:]or tags:report(tg)
