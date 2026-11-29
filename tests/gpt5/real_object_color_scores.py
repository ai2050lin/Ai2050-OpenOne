"""Object-level descriptive scores, held-out predictions and predeclared native contrasts."""
from collections import Counter
import numpy as np


def distribution(x):
    a=np.exp(x-x.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)


def js(p,q):
    p=np.asarray(p);q=np.asarray(q)
    m=(p+q)/2
    return float((p*np.log(np.maximum(p,1e-15)/np.maximum(m,1e-15))+q*np.log(np.maximum(q,1e-15)/np.maximum(m,1e-15))).sum()/2)


def interval(e,rng):
    if not e:return None
    vals=np.asarray(e)
    means=vals[rng.integers(len(vals),size=(10000,len(vals)))].mean(axis=1)
    return dict(n=len(e),mean=float(vals.mean()),ci99=np.quantile(means,[.005,.995]).tolist(),positive=int((vals>0).sum()))


def summarize(rows,g36,g39,arms,choices,seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    rng=np.random.default_rng(seed)
    behavior={};predict={};effects={};examples=[]
    for frame in (0,1):
        f=[(i,r) for i,r in enumerate(rows) if r['frame']==frame]
        train=[i for i,r in f if r['source']=='CoDa' and r['split']=='train']
        trained={rows[i]['noun'] for i in train}
        test=[i for i,r in f if r['source']=='CoDa' and r['split']=='test' and r['noun'] not in trained]
        y=np.array([r['scores'] for r in rows]);y-=y.mean(axis=-1,keepdims=True)
        base=y[train].mean(axis=0)
        reference=np.mean([rows[i]['label'] for i in train],axis=0)
        for label,sel in [('photo',[r for _,r in f if r['source']=='VG'])]+[(group,[rows[i] for i in test if rows[i]['group']==group]) for group in ('Single','Multi','Any')]:
            if not sel:continue
            behavior[f'{frame}-{label}']=dict(n=len(sel),unrestricted_top1_hits=sum(r['correct'] for r in sel),
                modal_color_hits=sum(int(np.argmax(r['scores']))==r['target'] for r in sel),
                mean_reference_mass_on_model_choice=float(np.mean([r['label'][int(np.argmax(r['scores']))] for r in sel])),
                mean_js_nats=float(np.mean([js(distribution(np.array(r['scores'])),r['label']) for r in sel])),
                prior_js_nats=float(np.mean([js(reference,r['label']) for r in sel])))
        unit=np.concatenate([g36[:,:,2],g39[:,:,2]],axis=-1)
        scaler=StandardScaler().fit(unit[train])
        utrain=scaler.transform(unit[train]);utest=scaler.transform(unit[test])
        tf=TfidfVectorizer(analyzer='char',ngram_range=(3,3))
        lex=tf.fit_transform([rows[i]['noun'] for i in train]).toarray()
        lt=tf.transform([rows[i]['noun'] for i in test]).toarray()
        baseline=float(np.mean((y[test]-base)**2))
        for name,a,b in [('noun_trigrams',lex,lt),('native12',utrain,utest),('joint',np.c_[lex,utrain],np.c_[lt,utest])]:
            predicted=Ridge(alpha=1,solver='cholesky').fit(a,y[train]).predict(b)
            mse=float(np.mean((y[test]-predicted)**2))
            predict[f'{frame}-{name}']=dict(train=len(train),heldout=len(test),mse=mse,mean_baseline_mse=baseline,r2_against_train_mean=1-mse/baseline,
                                               modal_model_choice_hits=int((predicted.argmax(-1)==y[test].argmax(-1)).sum()))
        erows=[r for _,r in f if r['causal']]
        for arm,ctl,doses in [('head','head_control',['head']),('b36','b36_control',['b36']),('b39','b39_control',['b39']),
                              ('head_restore_groups','head_restore_control',['rescue36','rescue39'])]:
            es=[]; flips=[]; rejected=Counter()
            for r in erows:
                data=r['causal'];native=data['scores'][0];target=r['target']
                def margin(scores):
                    return scores[target]-max(s for i,s in enumerate(scores) if i!=target)
                if not data['restored']:
                    rejected['restoration']+=1;continue
                if any(dose<.01 or not .9<=cmpdose/dose<=1.1 for dose,cmpdose in (data['doses'][k] for k in doses)):
                    rejected['dose']+=1;continue
                j=arms.index(arm);k=arms.index(ctl)
                effect=margin(data['scores'][k])-margin(data['scores'][j])
                if arm=='head_restore_groups':effect=-effect
                es.append(effect);flips.append(int(data['top'][j]!=data['top'][0]))
                if (effect < -1 or data['top'][j]!=data['top'][0]) and len(examples)<20:
                    examples.append(dict(case_id=r['case_id'],arm=arm,effect=effect,native_margin=margin(native)))
            ci=interval(es,rng)
            effects[f'{frame}-{arm}']=dict(total=len(erows),matched=len(es),invalid=dict(rejected),change_free_token=sum(flips),stats=ci,
                passed=bool(ci and len(es)>=16 and len(es)>=.8*len(erows) and ci['ci99'][0]>0))
    return dict(behavior=behavior,prediction=predict,effects=effects,arms=arms,examples=examples,
                causal_rows=sum(bool(r['causal']) for r in rows),rows=len(rows),native_restored_rows=sum(bool(r['causal'] and r['causal']['restored']) for r in rows))
