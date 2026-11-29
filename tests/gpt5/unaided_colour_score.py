"""Cross-frame evaluation with disjoint connected noun families and frozen baselines."""
from collections import Counter,defaultdict
import numpy as np
from unaided_colour_memory import COLORS,D,file_sha,lines,read,save,write_lines

def floatbits(bits):
    return (bits.astype(np.uint32)<<16).view(np.float32)

def matrices():
    native=read(D/'native.json');assert native['exact']
    ids=[];features=defaultdict(list)
    for name,sha in native['files'].items():
        assert file_sha(D/name)==sha
        with np.load(D/name,allow_pickle=False) as raw:
            ids+=raw['ids'].tolist()
            for key in ('embed','before20','after20','write20','after39','span_mean'):
                features[key].append(raw[key].copy() if key=='span_mean' else floatbits(raw[key]))
    return ids,{k:np.concatenate(v) for k,v in features.items()}

def ridge(X,train,test,Y):
    data=X.astype(np.float64);center=data[train].mean(0);data-=center
    norm=np.linalg.norm(data,axis=1,keepdims=True)
    data/=np.maximum(norm,1.e-10);a=data[train];b=data[test];targets=Y[train];prior=targets.mean(0)
    return ((b@a.T)@np.linalg.solve(a@a.T+np.eye(len(a)),targets-prior)+prior).argmax(1)

def grams(name):
    w='  '+name+'  ';return {w[i:i+3] for i in range(len(w)-2)}

def evaluate():
    qs=lines(D/'questions.jsonl');out=lines(D/'native-answers.jsonl')
    ids,X=matrices();assert ids==[q['case_id'] for q in qs]==[r['case_id'] for r in out]
    groups=np.array([q['family_id'] for q in qs]);st=np.array([q['stage'] for q in qs]);fr=np.array([q['frame'] for q in qs])
    assert not set(groups[st=='fit'])&set(groups[st=='eval'])
    label=np.array([COLORS.index(q['expected']) for q in qs]);Y=np.eye(len(COLORS))[label]
    active=sorted(set(groups[st=='eval']));names=[grams(q['noun']) for q in qs]
    inputs={'mean_embedding':X['span_mean'],'last_embedding':X['embed'][:,1],'name_B20':X['after20'][:,1],
            'before_MLP':X['before20'][:,1],'MLP_write':X['write20'][:,1],'following_period':X['after20'][:,2],
            'before_name':X['after20'][:,0],'name_B39':X['after39'][:,1],'asked_B39':X['after39'][:,3]}
    baselines=['majority','category','spelling','mean_embedding','last_embedding'];summaries=[];effects=[];balance={}
    for f in (0,1):
        train=np.flatnonzero((st=='fit')&(fr!=f));test=np.flatnonzero((st=='eval')&(fr==f))
        for frame in (0,1):
            rows=np.flatnonzero(fr==frame)
            assert np.all(X['embed'][rows,0]==X['embed'][rows[0],0])
        def vote(ix):return int(Y[ix].sum(0).argmax())
        mode=vote(train);preds={k:ridge(v,train,test,Y) for k,v in inputs.items()}
        preds.update(majority=[],category=[],spelling=[])
        for i in test:
            same=[j for j in train if qs[j]['category']==qs[i]['category']]
            preds['majority'].append(mode);preds['category'].append(vote(same) if same else mode)
            near=sorted(train,key=lambda j:(-len(names[i]&names[j])/len(names[i]|names[j]),qs[j]['id']))[:5]
            preds['spelling'].append(vote(near))
        by={}
        for key,values in preds.items():
            good=np.array(values)==label[test]
            group_rates=np.array([good[groups[test]==g].mean() for g in active])
            by[key]=group_rates
            for i,x in zip(test,values):
                out[i].setdefault('predictions',{})[key]=COLORS[int(x)]
        n=len(test);fmt=sum(out[i]['word'] in COLORS for i in test);correct=sum(out[i]['correct'] for i in test)
        summaries.append(dict(frame=f,eval_n=n,fit_n=len(train),correct=correct,format=fmt,
            class_counts=dict(Counter(qs[i]['expected'] for i in test)),
            methods={k:dict(hits=int(np.count_nonzero(np.asarray(preds[k])==label[test])),family_accuracy=float(a.mean())) for k,a in by.items()}))
        effects.extend(by['name_B20']-by[k] for k in baselines)
        rows=np.flatnonzero(fr==f)
        balance[str(f)]=dict(before_name_max_abs=float(np.abs(X['after20'][rows,0]-X['after20'][rows[0],0]).max()),
            exact_prefix_ids=all(qs[i]['input_ids'][:qs[i]['span'][0]]==qs[rows[0]]['input_ids'][:qs[rows[0]]['span'][0]] for i in rows))
    rng=np.random.default_rng(3193);boot=rng.integers(len(active),size=(10000,len(active)))
    delta=np.array(effects);joint=float(np.quantile(delta[:,boot].mean(2).min(0),.05))
    behavior=all(v['correct']/v['eval_n']>=.65 and v['format']/v['eval_n']>=.85 and len(v['class_counts'])>=4 for v in summaries) and len(active)>=24
    prediction=len(active)>=24 and bool(delta.mean(1).min()>=.05 and joint>0)
    for i,r in enumerate(out):
        r['missing_causal']='尚无本实验的因果干预或恢复。'
        if st[i]=='fit':r['predictions']=None
    write_lines(D/'case_results.jsonl',out)
    result=dict(run=read(D/'registration.json')['id'],objects=len(qs)//2,prompts=len(qs),
        fit_families=len(set(groups[st=='fit'])),eval_families=len(active),heldout=summaries,
        behavior_pass=behavior,primary_decode_pass=prediction,minimum_point_gain=float(delta.mean(1).min()),
        simultaneous_lower=joint,technical=balance,next_independent_causal_eligible=behavior and prediction)
    save(D/'conclusion.json',result);print(result,flush=True)

if __name__=='__main__':evaluate()
