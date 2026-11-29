"""Predict native answer-site activation contrasts without held answers as inputs."""
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from safetensors import safe_open
from threadpoolctl import threadpool_limits
from colour_community_fields import MODEL,bits
from epithet_early_pair import OUT,WORK,file_sha,lines,opened,read,save,write_lines

def spelling(word,count):
    out=np.zeros(5120,dtype='f4')
    framed='^'+word.lower()+'$'
    for width in (1,2,3):
        for i in range(len(framed)-width+1):
            h=hashlib.sha256(framed[i:i+width].encode('utf8')).digest()
            k=int.from_bytes(h[:4],'big')%5118
            out[k]+=1
    out[-2:]=[len(word),count]
    return out

def native(q,plan):
    from shared.dist_protocol.natural_register_runner import snapshot
    assert snapshot(MODEL)==plan['acquisition']['model_snapshot']
    weights=read(MODEL/'model.safetensors.index.json')['weight_map']
    key='model.embed_tokens.weight'
    with safe_open(MODEL/weights[key],framework='pt',device='cpu') as s: table=s.get_tensor(key)
    wanted={r['case_id']:i for i,r in enumerate(q)}
    fields={name:np.zeros((len(q),width),dtype='u2') for name,width in [('e0',5120),('g0',5120),('e8',5120),('g8',5120),('a',17408)]}
    counts={k:np.zeros(len(q),dtype='i4') for k in fields}
    for filename,sha in plan['analysis']['selection']['fields'].items():
        assert file_sha(WORK/filename)==sha
        with np.load(WORK/filename,allow_pickle=False) as f:
            select=[wanted[c] for c in f['ids'].tolist()]
            if filename.endswith('B39.npz'):
                fields['a'][select]=f['a'];counts['a'][select]+=1
            else:
                layer=0 if 'B00-' in filename else 8
                assert f['roles'].tolist()==['genus_last','epithet_last','last_prompt']
                block=f['bits'][f['layers'].tolist().index(layer)]
                for j,t in enumerate(['g','e']):
                    name=t+str(layer);fields[name][select]=block[:,j];counts[name][select]+=1
    assert all((v==1).all() for v in counts.values())
    pool=[];chars=[]
    for i,r in enumerate(q):
        ep=[r['input_ids'][k] for k in r['e_positions']]
        vectors=table[ep].float().numpy()
        assert np.array_equal(vectors[-1],bits(fields['e0'][i]))
        pool.append(vectors.mean(0));chars.append(spelling(r['epithet'],len(ep)))
    np.savez_compressed(OUT/'native.npz',ids=list(wanted),e0=fields['e0'],e8=fields['e8'],a=fields['a'])
    return fields,dict(b8=bits(fields['e8']),static_last=bits(fields['e0']),pooled=np.stack(pool),char=np.stack(chars))

def contrasts(q,fields):
    groups=defaultdict(dict)
    for i,r in enumerate(q):groups[r['stage'],r['family_id'],r['frame'],r['i']][r['j']]=i
    pairs=[]
    for (stage,family,frame,gi),indices in sorted(groups.items()):
        left,right=[indices[j] for j in (0,1)]
        u,v=q[left],q[right];a=u['reads'][1];b=u['reads'][0]
        assert u['genus']==v['genus'] and u['epithet']!=v['epithet'] and u['reads']==v['reads']
        assert u['e_positions']==v['e_positions'] and u['input_ids'][:b+1]==v['input_ids'][:b+1]
        assert u['input_ids'][a+1:]==v['input_ids'][a+1:] and u['prompt'].replace(u['noun'],'[NAME]')==v['prompt'].replace(v['noun'],'[NAME]')
        assert all(np.array_equal(fields[k][left],fields[k][right]) for k in ('g0','g8'))
        pairs.append(dict(id=f"{stage}/{family}/{frame}/g{gi}",stage=stage,family=family,frame=frame,genus_index=gi,genus=u['genus'],
             left=left,right=right,ids=[u['case_id'],v['case_id']],names=[u['noun'],v['noun']],epithets=[u['epithet'],v['epithet']]))
    assert len(pairs)==192 and len({r['family'] for r in pairs})==48
    return pairs

def fit(X,Y):
    train=X.astype('f8');scale=np.sum(train*train)/len(X)
    assert scale>0
    gram=train@train.T/scale
    alpha=np.linalg.solve(gram+np.eye(len(X))*(.05*len(X)),Y.astype('f8'))
    return train,scale,alpha

def predict(model,X):
    train,scale,alpha=model
    return ((X.astype('f8')@train.T/scale)@alpha).astype('f4')

def scores(y,forecast):
    a=y.astype('f8');b=forecast.astype('f8');d=b-a
    den=np.linalg.norm(a)*np.linalg.norm(b)
    j=int(np.argmax(np.abs(d)));rmse=float(np.sqrt(np.mean(d*d)))
    nr=float(np.sqrt(np.mean(a*a)))
    return dict(rmse=rmse,relative=rmse/nr if nr>0 else None,cosine=float(a@b/den) if den else None,
                positive_dot=bool(a@b>0) if den else None,worst=j,worst_true=float(a[j]),worst_pred=float(b[j]))

def summarize(held,target,preds):
    rng=np.random.default_rng(3233);families=sorted({e['family'] for e in held});boots=rng.integers(len(families),size=(10000,len(families)))
    def group(items):
        def avg(name,key):
            vals=[r['scores'][name][key] for r in items if r['scores'][name][key] is not None]
            return float(np.mean(vals)) if vals else None
        return dict(n=len(items),families=len({r['family'] for r in items}),methods={n:{k:avg(n,k) for k in ('rmse','relative','cosine','positive_dot')} for n in preds})
    groups={'all':group(held)}
    for frame in (0,1):groups['frame'+str(frame)]=group([r for r in held if r['frame']==frame])
    for label,mask in [('same_word',lambda r:r['answers'][0]==r['answers'][1]),('different_word',lambda r:r['answers'][0]!=r['answers'][1]),
             ('references_match',lambda r:all(r['correct'])),('either_wrong',lambda r:not all(r['correct'])),
             ('sources_both',lambda r:all(x=='corroborated' for x in r['grades']))]:
        groups[label]=group([r for r in held if mask(r)])
    def per(name):return np.array([np.mean([r['scores'][name]['rmse'] for r in held if r['family']==f]) for f in families])
    main=per('b8');compare={}
    for n in ('zero','char','static_last','pooled','other_genus'):
        base=per(n);gain=base-main
        compare[n]=dict(relative=float(gain.mean()/base.mean()),lower=float(np.quantile(gain[boots].mean(1),.05/5)),
            both=bool(all(groups['frame'+str(f)]['methods']['b8']['rmse']<groups['frame'+str(f)]['methods'][n]['rmse'] for f in (0,1))))
    # The two genera share exactly the same two word endings. Only context
    # can predict a difference between their two within-genus contrasts.
    index={(r['family'],r['frame'],r['genus_index']):i for i,r in enumerate(held)}
    extra=[]
    for f in families:
        for frame in (0,1):
            i,j=[index[f,frame,g] for g in (0,1)]
            extra.append(dict(family=f,frame=frame,scores={n:scores(target[j]-target[i],p[j]-p[i]) for n,p in preds.items()}))
    write_lines(OUT/'genus-interactions.jsonl',extra)
    physical=[r for r in held if all(g=='corroborated' for g in r['grades']) and all(r['correct']) and r['references'][0]!=r['references'][1]]
    return dict(groups=groups,comparisons=compare,gate=bool(len(families)>=20 and all(v['relative']>=.05 and v['lower']>0 and v['both'] for v in compare.values())),
        independent_held=len(families),strict_reference_families=len({e['family'] for e in physical}),qualified_physical_edges=len(physical),
        interaction=group(extra),interaction_by_frame={str(f):group([r for r in extra if r['frame']==f]) for f in (0,1)})

def run(plan):
    with threadpool_limits(limits=4):
        print('1/4 核对 12 个原场分片、模型与种名末位',flush=True)
        q=lines(OUT/'questions.jsonl')
        assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256']
        raw,features=native(q,plan);pairs=contrasts(q,raw)
        train=[r for r in pairs if r['stage']=='discovery'];held=[r for r in pairs if r['stage']=='confirm']
        assert len(train)==len(held)==96
        assert not {s for r in train for s in [r['genus'],*r['epithets']]} & {s for r in held for s in [r['genus'],*r['epithets']]}
        def delta(values,rows):return np.stack([values[r['right']]-values[r['left']] for r in rows])
        a=bits(raw['a']);fit_y=delta(a,train)
        print('2/4 只用发现家族拟合四个等预算预测器',flush=True)
        preds={n:predict(fit(delta(x,train),fit_y),delta(x,held)) for n,x in features.items()}
        index={(r['family'],r['frame'],r['genus_index']):i for i,r in enumerate(held)}
        peers=[index[r['family'],r['frame'],1-r['genus_index']] for r in held]
        assert all(r['epithets']==held[j]['epithets'] and r['genus']!=held[j]['genus'] for r,j in zip(held,peers))
        preds.update(other_genus=preds['b8'][peers],misassigned=-preds['b8'],zero=np.zeros_like(preds['b8']))
        np.savez_compressed(OUT/'predictions.npz',ids=[r['id'] for r in held],**{k:v for k,v in preds.items() if k in features})
        print('3/4 留出预测已落盘，联结实际答案并逐单元评分',flush=True)
        outcome={v['case_id']:v for v in opened('case_results.jsonl')}
        for r in pairs:
            rs=[outcome[n] for n in r['ids']]
            for v,k in zip(rs,[r['left'],r['right']]):assert v['input']==q[k]['prompt'] and v['noun']==q[k]['noun']
            r.update(answers=[v['output'] for v in rs],correct=[v['correct'] for v in rs],references=[v['expected'] for v in rs],
                     grades=[v['grade'] for v in rs],first_ids=[v['first_token_id'] for v in rs],eos=[v['eos'] for v in rs])
        truth=delta(a,held)
        for i,r in enumerate(held):
            r['scores']={n:scores(truth[i],values[i]) for n,values in preds.items()};r['peer']=held[peers[i]]['id']
        write_lines(OUT/'pairs.jsonl',pairs)
        results=[]
        for r in pairs:
            for side,j in enumerate([r['left'],r['right']]):
                v=outcome[q[j]['case_id']]
                results.append(q[j]|dict(pair=r['id'],side=side,output=v['output'],first_token_id=v['first_token_id'],generated_ids=v['generated_ids'],
                     eos=v['eos'],correct=v['correct'],missing_forecast=None if r['stage']=='confirm' else '发现题用于拟合，未列入留出预测'))
        write_lines(OUT/'case_results.jsonl',results)
        out=summarize(held,truth,preds);save(OUT/'conclusion.json',out)
        print('4/4 完成，独立留出家族',out['independent_held'],'主门',out['gate'],flush=True)
