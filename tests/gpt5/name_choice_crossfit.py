"""Forecast the actual complete colour word across wording and held-out genus pairs."""
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys
import numpy as np
from scipy.special import logsumexp
from fresh_suffix_pairs import ROOT,RESULT,read,rows,save,write_lines,file_sha,digest,COLORS,Client,checked_dir,validate_plan
from deploy.test_archive_client import runtime_identity
from tools.power_analysis import check_phase

ENTRY=Path(__file__).resolve()
OUT=RESULT/'name_choice_crossfit_v1'
PARENT=RESULT/'fresh_suffix_pairs_v1'
WORK=ROOT/read(PARENT/'closeout.json')['work']
METHOD='genus-pair-endogenous-choice.v1'
WHY='首次在新属等长对的已测原场上，跨问法并整对排除训练家族，预测模型完整答词和同错、异答，比较直接属名、两个后继位置、末层门值及同预算随机组。'
UNITS=[6914,5605,16269,14121,13834,8578,16400,578]
LABELS=[*COLORS,'(other)']
RULE=dict(material='Use only discovery questions and the three native batches actually measured in Phase 3184. Exclude all previously sealed questions. Prior outcomes have been reported. This is retrospective group cross-fitting and discovery, with no new lockbox evidence. Unit is genus pair (two genera and shared epithet), 49 unique pairs. Family and phrasing are BOTH excluded from each training fold. No inference across botanical families.',
    estimator='Train on observed complete answer (11 colours plus other), never documentary truth. For each target wording hold out one whole genus pair, train only on OTHER wording and other pairs. One-hot ridge, unpenalized intercept. Each feature is centered and divided by its training standard deviation (floor 1e-5), then divided by sqrt(number of coordinates); dual ridge lambda=1, common to all. Text baseline nearest training name via character trigram Jaccard; ties alphabetical. Baselines overall training modal choice, empirical genus reference mode from outside focal panel, text spelling. Reference is only used in evaluation or the identified external baseline. End-token and full generated output unseen by every predictor.',
    views='Fixed heads and native coordinates: B37/H26 first following token probability-weighted V, unweighted V, attention mass, adjacent weighted V, B28/H6 genus weighted V and B0 first following V. Fixed eight B39 G, U, A separately. Compare A to 64 fixed seed groups of eight sampled without replacement within group, excluding candidates. Pre-MLP last-position residual as a separate ridge predictor and as an untuned native final-RMSNorm/colour-unembedding lens. The lens only looks at 11 predefined spelling groups and is evaluated against the full generated answer; does not read final logits as features. Terminal residual used solely as numerical check. Pre-MLP lens margin is a downstream reference, not evidence of upstream sufficiency.',
    gate='Exploratory screening, both wordings separately: at least 26 genus pairs and 8 actual equal and 8 actual differing answer pairs. A source candidate B37 first weighted V must predict >=60% complete words and >=60% of actual differing pairs with BOTH words correct, exceed each of modal, spelling, external genus, direct and adjacent by >=.05 mean exact accuracy with paired cluster-bootstrap minimum 99% lower bound >0. B39 A8 independently satisfies the same behaviour bars and the same .05 and 99% lower>0 tests on the 3 basic baselines, and strictly beats >=61/64 random sets on exact accuracy. Bootstrap conditional on fitted predictions with overlapping training folds; no population confidence claim. Passing permits freezing a prospective test only. No new native intervention or lockbox use in this analysis.',
    diagnostics='Report exact complete word, both names right/entire pair, same vs changed classification and majority baseline, stable wrong answers across both wordings per name, head correct/incorrect on physically wrong and correct answers. Report descriptive strata for broad versus residual mistakes by pre-MLP margin. Repeat scoring independently from archived per-case forecasts. Preserve all exceptions, ties, missing outcomes and source hashes.')


def freeze(token):
    checked_dir(OUT,200*2**20,operation='新属模型选词的跨问法和家族验证')
    cl=Client(token_file=token);matches=[]
    for key,q in [('method',METHOD),('q','属名'),('q','种加词'),('q','后继'),('q','B37/H26'),('q','B28/H6'),('q','B39'),('q','白黄'),('q','同类')]:
        response=cl.request('/runs?'+urlencode({key:q,'limit':30}))
        matches.append(dict(query=q,n=response['total'],matches=[{k:i.get(k) for k in ('id','title','reason','state')} for i in response['items']]))
    if matches[0]['n']:raise ValueError('Method already registered')
    a=read(PARENT/'closeout.json');ack=cl.request('/runs/'+a['run']+'/receipt?verify=true')
    assert ack['readback_verified'] and not ack['missing_core_roles'] and ack['receipt_sha256']==a['receipt']
    src={r['name']:r['sha256'] for r in ack['artifacts'] if r['name'] in ('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json','reproducibility.json') or r['name'].endswith('.npz')}
    assert all(file_sha(WORK/k)==v for k,v in src.items())
    save(OUT/'history.json',dict(matches=matches,source=a['run'],receipt=a['receipt'],files=src,new_validation=WHY))
    qs=[r for r in rows(WORK/'questions.jsonl') if r['stage']=='discovery'];assert len(qs)==196
    families=sorted({r['family_id'] for r in qs});assert len(families)==49
    write_lines(OUT/'questions.jsonl',qs)
    old=read(WORK/'protocol.json');h=file_sha(ENTRY)
    p=old|dict(title='同样读到新物名，能否预报模型实际会说哪个颜色？',objective=WHY,principle=RULE['estimator'],
        hypothesis='名字后首位的读取比紧邻位置和直接属名更能预报完整的内生色词。末层八单元的乘积单独与随机组比较。', alternatives='共同默认色、类别和拼写先验，名字普遍传播，末层随机组也能读出。',criteria=RULE['gate'],entrypoint_sha256=h,execution_args=['analyse'],
        dataset=old['dataset']|dict(id=METHOD,case_count=len(qs),content_sha256=file_sha(OUT/'questions.jsonl'),questions_file_sha256=file_sha(OUT/'questions.jsonl'),split_manifest_sha256=digest(families),exposure=RULE['material']),
        analysis=dict(method_version=METHOD,code_sha256=h,scoring_sha256=digest(RULE),selection=dict(rules=RULE,units=UNITS,classes=LABELS,families=families,history=file_sha(OUT/'history.json'),power=check_phase(.35,len(families),.40),runtime=digest(runtime_identity())),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p)
    pf=cl.preflight(p);save(OUT/'preflight.json',pf)
    assert any(m['run_id']==a['run'] and 'same_acquisition_key' in m['reasons'] for m in pf['matches'])
    reg=cl.start(pf,'native-choice-'+digest(p)[:18],'analysis_only',WHY,a['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py');print(reg['id'],flush=True)


def floats(bits):
    return (bits.astype(np.uint32)<<16).view(np.float32)


def lens_parameters(choices):
    import torch
    from safetensors import safe_open
    from fresh_suffix_pairs import P
    P.checked_model_snapshot()
    model=ROOT/'models/hf/Qwen3-14B'
    index=read(model/'model.safetensors.index.json')['weight_map']
    tokenids=sorted(set(sum(choices,[])))
    with safe_open(str(model/index['lm_head.weight']),framework='pt',device='cpu',backend='pread') as f:
        s=f.get_slice('lm_head.weight');weight=torch.stack([s[i:i+1][0] for i in tokenids]).float().numpy()
    with safe_open(str(model/index['model.norm.weight']),framework='pt',device='cpu',backend='pread') as f:
        gain=f.get_tensor('model.norm.weight').float().numpy()
    indices=[[tokenids.index(i) for i in group] for group in choices]
    return weight,gain,read(model/'config.json')['rms_norm_eps'],indices


def lens(x,params):
    w,g,eps,indices=params
    logits=(x/np.sqrt((x*x).mean(1,keepdims=True)+eps)*g)@w.T
    return np.stack([logsumexp(logits[:,ix],axis=1) for ix in indices],axis=1)


def native_data(qs):
    old=read(WORK/'protocol.json')
    pars=lens_parameters(old['analysis']['selection']['choices'])
    pool=np.setdiff1d(np.arange(17408),UNITS)
    rng=np.random.default_rng(3185)
    random=[rng.choice(pool,8,replace=False) for _ in range(64)]
    save(OUT/'candidate.json',dict(heads=[[37,26,2],[37,26,3],[28,6,0],[0,26,2]],units=UNITS,random=np.asarray(random).tolist()))
    from collections import defaultdict
    fields=defaultdict(list);ids=[]
    for start in range(0,len(qs),96):
        with np.load(WORK/f'discovery-{start}-heads.npz') as h,np.load(WORK/f'discovery-{start}-B39.npz') as b:
            batch=h['ids'].tolist();assert batch==b['ids'].tolist();ids.extend(batch)
            mass,z,v=h['mass'],h['z'],h['v']
            fields['suffix'].append(z[:,2,2]);fields['value'].append(v[:,2,0]);fields['prob'].append(mass[:,2,2,None])
            fields['adjacent'].append(z[:,2,3]);fields['genus_head'].append(z[:,1,0]);fields['embedding_value'].append(v[:,0,0])
            post=floats(b['post']);fields['post'].append(post);fields['pre_lens'].append(lens(post,pars));fields['final_qa'].append(lens(floats(b['y']),pars))
            for k in ('g','u','a'):
                x=b[k];fields[k].append(floats(x[:,UNITS]))
                if k=='a':
                    for j,ix in enumerate(random):fields[f'random{j:02}'].append(floats(x[:,ix]))
        print('Reused native fields',len(ids),'/',len(qs),flush=True)
    assert ids==[q['case_id'] for q in qs]
    return {k:np.concatenate(v) for k,v in fields.items()}


def estimate(x,train,test,y):
    a=x[train].astype(np.float64);b=x[test].astype(np.float64)
    mean=a.mean(0);scale=np.maximum(a.std(0),1e-5)*np.sqrt(a.shape[1])
    a=(a-mean)/scale;b=(b-mean)/scale
    labels=y[train];prior=labels.mean(0)
    # Same centred ridge optimum in the smaller linear system.
    if a.shape[1]<len(train):
        return prior+b@np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@(labels-prior))
    return prior+(b@a.T)@np.linalg.solve(a@a.T+np.eye(len(train)),labels-prior)


def trigrams(name):
    text='  '+name.lower()+'  '
    return {text[j:j+3] for j in range(len(text)-2)}


def score(rows_,fr):
    rr=[r for r in rows_ if r['frame']==fr];families=sorted({r['family'] for r in rr})
    groups=[[r for r in rr if r['family']==f] for f in families]
    assert all(len(g)==2 for g in groups)
    change=np.asarray([a['actual']!=b['actual'] for a,b in groups]);n=len(groups)
    methods=list(rr[0]['predictions']);controls=['modal','spelling','genus_prior']
    rng=np.random.default_rng(3185+fr);draw=rng.integers(n,size=(12000,n))
    hits={};table={}
    for m in methods:
        good=np.asarray([[r['predictions'][m]==r['actual'] for r in g] for g in groups])
        true=np.asarray([[r['actual']==r['reference'] for r in g] for g in groups]);hits[m]=good.mean(1)
        pred_different=np.array([a['predictions'][m]!=b['predictions'][m] for a,b in groups])
        stable_wrong=np.asarray([[r['stable_wrong'] for r in g] for g in groups])
        both=good.all(1)
        table[m]=dict(hits=int(good.sum()),both=int(both.sum()),changed_both=int(both[change].sum()),same_both=int(both[~change].sum()),
            relation=int((pred_different==change).sum()),real_correct_hits=int(good[true].sum()),real_wrong_hits=int(good[~true].sum()),
            stable_wrong_hits=int(good[stable_wrong].sum()))
    def passes(m, competitors):
        diff=np.stack([hits[m]-hits[k] for k in competitors],axis=1)
        low=float(np.quantile(diff[draw].mean(1).min(1),.01));adv=diff.mean(0)
        random_wins=sum(table[m]['hits']>table[k]['hits'] for k in table if k.startswith('random'))
        criteria=dict(size=n>=26 and min(change.sum(),(~change).sum())>=8,exact=table[m]['hits']>=.60*2*n,
            differing_pairs=bool(change.any() and table[m]['changed_both']>=.60*change.sum()),
            baselines=bool(np.all(adv>=.05) and low>0),random=(m!='a' or random_wins>=61))
        return dict(passed=bool(all(criteria.values())),criteria={k:bool(v) for k,v in criteria.items()},min_99_lower=low,
            margins=dict(zip(competitors,adv.tolist())),random_groups_beaten=int(random_wins) if m=='a' else None)
    return dict(frame=fr,pairs=n,different=int(change.sum()),same=int((~change).sum()),relation_majority=int(max(change.sum(),(~change).sum())),
        real_correct=sum(r['reference']==r['actual'] for r in rr),stable_wrong=sum(r['stable_wrong'] for r in rr),
        methods=table,gates={'suffix':passes('suffix',controls+['adjacent','genus_head']),'a':passes('a',controls)})


def analyse():
    from threadpoolctl import threadpool_limits
    p=read(OUT/'protocol.json');hist=read(OUT/'history.json');r=read(OUT/'registration.json')
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and r['state']=='running' and file_sha(OUT/'history.json')==p['analysis']['selection']['history']
    assert all(file_sha(WORK/k)==h for k,h in hist['files'].items()) and file_sha(OUT/'questions.jsonl')==p['dataset']['content_sha256']
    qs=rows(OUT/'questions.jsonl');old={r['case_id']:r for r in rows(WORK/'case_results.jsonl') if r['stage']=='discovery'}
    family=np.asarray([q['family_id'] for q in qs]);frame=np.asarray([q['frame'] for q in qs])
    names=[q['noun'] for q in qs];terms=list(map(trigrams,names))
    targets=[r['word'] if r['eos'] and r['word'] in COLORS else '(other)' for r in (old[q['case_id']] for q in qs)]
    labels=np.eye(len(LABELS))[np.asarray([LABELS.index(w) for w in targets])]
    with threadpool_limits(limits=2):
        fields=native_data(qs)
        final=fields.pop('final_qa');pre=fields.pop('pre_lens')
        pred={k:np.full(len(qs),-1,int) for k in [*fields,'modal','spelling','genus_prior','lens']}
        pred['lens']=pre.argmax(1);pred['genus_prior']=np.array([LABELS.index(q['baselines']['genus']) for q in qs])
        for fr in (0,1):
            for g in p['analysis']['selection']['families']:
                test=np.where((frame==fr)&(family==g))[0];train=np.where((frame!=fr)&(family!=g))[0]
                assert len(test)==2 and len(train)==96 and set(names[i] for i in train).isdisjoint(names[i] for i in test)
                pred['modal'][test]=labels[train].mean(0).argmax()
                for i in test:
                    near=min(train,key=lambda j:(-len(terms[i]&terms[j])/len(terms[i]|terms[j]),names[j]))
                    pred['spelling'][i]=labels[near].argmax()
                for m,x in fields.items():pred[m][test]=estimate(x,train,test,labels).argmax(1)
            print('Cross-fitted wording',fr+1,'/ 2',len(pred),'forecasts per case',flush=True)
    assert all((v>=0).all() for v in pred.values())
    results=[];other={(name,int(fr)):target for name,fr,target in zip(names,frame,targets)}
    native=np.array([old[q['case_id']]['color_scores'] for q in qs])
    order=np.sort(pre,axis=1);margin=order[:,-1]-order[:,-2]
    for i,q in enumerate(qs):
        record=old[q['case_id']]
        results.append(dict(case_id=q['case_id'],family=q['family_id'],frame=q['frame'],name=q['noun'],reference=q['expected'],
            actual=targets[i],original_output=record['output'],generated_ids=record['generated_ids'],source=hist['source'],
            stable_wrong=bool(other[names[i],1-q['frame']]==targets[i] and targets[i]!=q['expected']),
            predictions={k:LABELS[v[i]] for k,v in pred.items()},pre_mlp_margin=float(margin[i]),pre_mlp_lens=pre[i].tolist(),
            final_qa_colour=COLORS[final[i].argmax()],archived_pooled_colour=COLORS[native[i].argmax()],missing=None))
    write_lines(OUT/'case_results.jsonl',results);reports=[score(results,fr) for fr in (0,1)]
    qa=dict(final_pooled_agreement=int((final.argmax(1)==native.argmax(1)).sum()),max_pooled_abs_difference=float(np.abs(final-native).max()))
    bins={}
    for name,mask in [('less_than_one',margin<1),('one_or_more',margin>=1)]:
        beds=[rr for rr,m in zip(results,mask) if m];bins[name]=dict(n=len(beds),pre_correct=sum(r['predictions']['lens']==r['actual'] for r in beds),suffix_correct=sum(r['predictions']['suffix']==r['actual'] for r in beds))
    code=read(WORK/'reproducibility.json')
    save(OUT/'reproducibility.json',dict(provenance=dict(git_sha=code['checkout_head'],git_dirty=True,model_path=str(ROOT/'models/hf/Qwen3-14B'),model_revision=p['acquisition']['model_snapshot'],seed=3185),parent=hist,runtime=runtime_identity(),analysis_script=file_sha(ENTRY),model_forward=False,tokenizer_sha=p['acquisition']['tokenizer_sha256']))
    save(OUT/'conclusion.json',dict(state='completed',run=r['id'],parent=hist['source'],n=len(qs),families=len(set(family)),frames=reports,
        stable_wrong_names=sum(row['stable_wrong'] and row['frame']==0 for row in results),qa=qa,post_margin_bins=bins,
        pass_routes=[k for k in ('suffix','a') if all(b['gates'][k]['passed'] for b in reports)],model_forwards=0,interventions=0))
    print('Completed family-excluded, cross-wording fits',qa,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':analyse()
