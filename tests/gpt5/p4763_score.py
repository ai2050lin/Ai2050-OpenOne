"""Estimate contrasts only on untrained word/subject families. Retain all actual rows."""
from p4763_forecast import *
from functools import lru_cache
@lru_cache(maxsize=12)
def bootstrap(n):return np.random.default_rng(4763).multinomial(n,np.ones(n)/n,4000)/n
def interval(x,blocks=None):
    v=np.asarray(x,dtype=float)
    if not len(v):return None
    if blocks is not None:v=np.stack([v[blocks==b].mean(0) for b in np.unique(blocks)])
    return [float(v.mean()),*np.quantile(bootstrap(len(v))@v,[.025,.975]).tolist()]
def compare(k):
    d,doc,rows,fit,hold=getset(k)
    path=R/f'{k}_forecast.npz';lock=read(R/f'{k}_prediction.json')
    assert lock['sha']==sha(path) and lock['code']==sha(src/'p4763_forecast.py')
    pred=dict(np.load(path));assert np.array_equal(hold,pred['hold'])
    f=dict(np.load(d/'scores.npz'))
    A=doc['arms'];ix=A.index
    orig=f['ids'][:,0,0];ref=np.array(doc['ref'])
    size=np.array(list(map(len,doc['seq'])))
    task=np.array([r['task']for r in rows])
    subj=np.array([r['subject']for r in rows]);valid=np.isin(np.arange(N),hold)
    sets={a:np.flatnonzero((task==a)&valid)for a in tasks}
    f0=f['lp'].astype(float)
    lp={a:f0[:,j]for j,a in enumerate(A)}
    loss={a:lp['clean']-lp[a]for a in A}
    m='both'if k=='qwen'else'attn'
    adv=lp['ctrl']-lp['off']
    z=np.concatenate([np.load(d/f'B{j}.npz')['z'] for j in sorted(doc['target'],key=int)],2).astype(float)
    label=[f'B{j}/U{u}'for j in sorted(doc['target'],key=int)for u in doc['target'][j]]
    c=dict(matched=adv,upAdv=lp[m+'Ctrl']-lp[m],rescue=lp['restore']-lp[m],rescueAdv=lp['restore']-lp['alt'],
         gateRescue=lp['gate']-lp[m],upRescue=lp['up']-lp[m],redistributed=lp['clean']-lp['shuffled'],
         retention=lp['retain']-lp['allOff'],retainAdv=lp['retain']-lp['retainCtrl'],
         entropy=f['entropy'][:,ix('off')]-f['entropy'][:,0],entropyAdv=f['entropy'][:,ix('off')]-f['entropy'][:,ix('ctrl')],
         margin=loss['off']-(f['alt'][:,0]-f['alt'][:,ix('off')]),
         zShift=abs(z[ix(m)]-z[0]).mean(1),zShiftAdv=(abs(z[ix(m)]-z[0])-abs(z[ix(m+'Ctrl')]-z[0])).mean(1))
    allstats={**loss,**c}
    panels={}
    for a,u in sets.items():
        obj=a in tasks[3:];blocks=subj[u] if obj else None
        ci={n:interval(v[u],blocks)for n,v in allstats.items()}
        scores={}
        same=orig[u]==ref[u]
        for j,b in enumerate(A):
            now=f['ids'][u,j,0];hit=now==ref[u]
            scores[b]=dict(flips=int(sum(now!=orig[u])),kl=float(f['kl'][u,j].mean()),meanEntropy=float(f['entropy'][u,j].mean()))
            if np.min(ref[u])>=0:
                scores[b].update(correct=int(hit.sum()),lost=int(sum(same&~hit)),gained=int(sum(~same&hit)),
                    refLoss=interval(f['ref'][u,0]-f['ref'][u,j],blocks),refLogP=float(f['ref'][u,j].mean()))
        yes=lambda *keys:all(ci[n][1]>0 for n in keys)
        damaged=(f['ids'][u,ix(m),0]!=orig[u])
        def count(b):
            same=f['ids'][u,ix(b),0]==orig[u]
            return [int(sum(damaged&same)),int(sum(~damaged&~same))]
        decisions=dict(positive=yes('off','matched'),reverse=ci['off'][2]<0 and ci['matched'][2]<0,
            mediated=yes(m,'upAdv','zShift','rescue','rescueAdv'),
            half=yes('allOff','retention','retainAdv')and ci['retention'][0]>=.5*ci['allOff'][0])
        extremal={b:[int(u[v[u].argmax()]),int(u[v[u].argmin()])]for b,v in [('off',loss['off']),('rescue',c['rescue'])]}
        pos=np.flatnonzero(np.isin(hold,u))
        accu={}
        baseline=((pred['baseline'][pos]-z[0,u])**2).sum(1)
        for key in ['global','baseline','hs0','hs8','hs14']:
            diff=pred[key][pos]-z[0,u]
            err=(diff**2).sum(1)
            accu[key]=dict(rmse=float(np.sqrt((diff**2).mean())),relativeMSEgain=float(1-err.sum()/max(1e-15,baseline.sum())),
                improvement=interval(baseline-err,blocks),
                firstSecond=(pred[key+'Token'][pos]==f['ids'][u,0,:2]).sum(0).tolist())
        panels[a]=dict(n=len(u),blocks=len(np.unique(blocks))if obj else len(u),ci=ci,arms=scores,verdict=decisions,examples=extremal,
            damaged=int(damaged.sum()),recoverAndHarm={b:count(b)for b in ['restore','alt','gate','up']},pred=accu,
            units={b:dict(avg=float(z[0,u,l].mean()),meanAbs=float(abs(z[0,u,l]).mean()),upChange=float(abs(z[ix(m),u,l]-z[0,u,l]).mean()))for l,b in enumerate(label)})
    pair={};matches={}
    for a,b in [('inside','before'),('copy','before'),('color','shape'),('hintColor','hintCopy'),('hintColor','color')]:
        u,v=sets[a],sets[b];assert [rows[i]['family']for i in u]==[rows[i]['family']for i in v]
        pair[a+'-'+b]={n:interval(allstats[n][u]-allstats[n][v],subj[u]if a in tasks[3:]else None)for n in ['off','matched','entropy','margin','shuffled','rescue']}
        candidates=[];prob=np.exp(lp['clean'])
        for i in u:
            for j in v[(orig[v]==orig[i])&(abs(size[v]-size[i])<=1)&(abs(prob[v]-prob[i])<=.1)]:
                candidates.append((abs(prob[i]-prob[j]),int(i),int(j)))
        used=set();picked=[]
        for _,i,j in sorted(candidates):
            if i not in used and j not in used:
                picked.append([i,j]);used.update([i,j])
        matches[a+'-'+b]=dict(n=len(picked),pairs=picked)
        if len(picked)>=50:
            p,q=np.array(picked).T
            matches[a+'-'+b].update(diagnostic=float((adv[p]-adv[q]).mean()))
    report=dict(model=k,primary='color'if k=='qwen'else'before',panels=panels,paired=pair,matched=matches)
    write(R/f'{k}_report.json',report)
    print(k,{a:(v['n'],round(v['ci']['off'][0],4),round(v['ci']['matched'][0],4),v['verdict']['mediated'])for a,v in panels.items()})
    return report
def cases(k,out):
    d,doc,rows,fit,hold=getset(k);f=dict(np.load(d/'scores.npz'))
    valid=set(fit)|set(hold)
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    @lru_cache(None)
    def dec(num):return tk.decode([int(num)],skip_special_tokens=False)
    for i,r in enumerate(rows):
        rec=dict(model=k,row=i,task=r['task'],source=r['source'],text=r['text'][k],family=r['family'],split=r['split'],eligible=i in valid,
              seq=doc['seq'][i],reference=doc['ref'][i],arms={})
        for j,a in enumerate(doc['arms']):
            tok=int(f['ids'][i,j,0])
            rec['arms'][a]=[tok,dec(tok),float(f['lp'][i,j]),float(f['entropy'][i,j]),float(f['ref'][i,j])if doc['ref'][i]>=0 else None]
        out.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    if len(sys.argv)>1:compare(sys.argv[1])
    else:
        write(R/'conclusion.json',{k:compare(k) for k in MODELS})
        with (R/'case_results.jsonl').open('w',encoding='utf8')as o:
            for k in MODELS:cases(k,o)
