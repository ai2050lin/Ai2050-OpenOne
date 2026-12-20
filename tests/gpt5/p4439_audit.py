import sys, time, json, traceback, shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client, runtime_identity, digest, file_sha, save, validate_plan
from deploy.storage_policy import check_write,checked_dir
START=time.monotonic()
BASE=ROOT/'tests/gpt5/result'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def step(s,i,n):
    d=time.monotonic()-START
    line=f'{s} {i}/{n} elapsed={d:.1f}s ETA={d*(n-i)/max(i,1):.1f}s'
    print(line,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)

"""CPU audit of P4439 frozen bilingual colour responses. No new model observations."""
import itertools
import numpy as np
from tools.provenance import provenance
from collections import Counter, defaultdict



from scipy.stats import binomtest
def normal(x):
    y=x-x.mean(0)
    return y/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),1e-30)

def unpack(v):
    assert v.dtype==np.uint16
    return (v.astype(np.uint32)<<16).view(np.float32)

def sig(x,y):
    diff=x.astype(int)-y.astype(int)
    a,b=int((diff==1).sum()),int((diff==-1).sum())
    return dict(plus=a,minus=b,net=a-b,n=len(x),p=float(binomtest(a,a+b).pvalue) if a+b else 1.)

def match(features,groups,ids,rows):
    # Fixed same-colour sets. A source and its translation use different sentence frames.
    scores={}
    allhits={}
    for kind in ('category','literal',*features):
        out=[]
        for f,tgt in [(0,3),(1,2),(3,0),(2,1)]:
            hits=np.zeros(len(ids),bool)
            for key,g in groups.items():
                if len(g)<3:continue
                first=ids[g,f]
                last=ids[g,tgt]
                if kind=='category':
                    m=np.equal.outer([rows[i]['kind'] for i in first],[rows[i]['kind'] for i in last]).astype(float)
                elif kind=='literal':
                    def toks(i):return set(rows[i]['ids'][j] for j in rows[i]['span'])
                    m=np.array([[len(toks(i)&toks(j)) for j in last] for i in first])
                else:
                    h=features[kind]
                    m=np.mean([normal(h[first,j])@normal(h[last,j]).T for j in range(h.shape[1])],axis=0)
                hits[g]=(m.argmax(1)==np.arange(len(g)))&((m==m.max(1,keepdims=True)).sum(1)==1)
            out.append(hits)
        scores[kind]=[int(x.sum()) for x in out]
        allhits[kind]=np.array(out)
    used=np.array(sorted(sum([v for v in groups.values() if len(v)>=3],[])))
    return dict(n=len(used),uniform_mean=sum(len(v)>=3 for v in groups.values()),hits=scores,
        both={k:int(x[:,used].all(0).sum()) for k,x in allhits.items()},
        caveat='Same category or identical token overlaps may tie; unique top-1 only. Candidate pool known. No generalization beyond old names.'),allhits

def transfer(prev,new,ok,strata):
    assert len(ok)==len(prev)
    tab=np.zeros((2,2),int)
    groups=defaultdict(list)
    for i in np.where(ok)[0]:
        tab[int(prev[i]),int(new[i])]+=1
        groups[strata[i]].append(i)
    obs=int(tab[1,1])
    rng=np.random.default_rng(44391)
    null=np.zeros(20000,int)
    movable=0
    for sg in groups.values():
        count=int(prev[sg].sum())
        y=int(new[sg].sum())
        if 0<count<len(sg) and 0<y<len(sg):movable+=len(sg)
        null+=rng.hypergeometric(count,len(sg)-count,y,len(null))
    return dict(tab=tab.tolist(),n=int(tab.sum()),n_variable=movable,overlap=obs,
                expected=float(null.mean()),p_enrichment=float((1+(null>=obs).sum())/(len(null)+1)))

def review(src,f):
    q=read(src/'questions.json');cfg=q['design'];rows=q['cases']
    res=read(src/'conclusion.json')
    assert res['primary_valid'] and cfg['size']==86
    n=cfg['size']
    ids=np.arange(n*4).reshape(n,4)
    for group in ids:
        assert len({rows[i]['fid'] for i in group})==1
        assert [(rows[i]['language'],rows[i]['frame']) for i in group]==[('en',0),('en',1),('zh',0),('zh',1)]
    with np.load(src/'read.npz') as z:
        scores=z['scores']
        heads=np.concatenate([unpack(z[f'head_{b}']) for b in (28,29,30,32)],1).reshape(len(rows),8,128)
        assert heads.shape==(len(rows),8,128)
        feats={'heads':heads,'units51':unpack(z['b34'])[:,None],'units39':unpack(z['b39'])[:,None],
               'scores':scores[0,None,:,:11].transpose(1,0,2)}
        dose={}
        for k in z:
            if k.startswith('dose_'):
                v=unpack(z[k])[:n*4]
                rat=v[:,1,1]/np.maximum(1e-12,v[:,0,1])
                dose[k]=int(((rat>=.9)&(rat<=1.1)&(v[:,:,0].min(1)>=.01)).sum())
    for p in sorted(src.glob('states_*.npz')):
        with np.load(p) as raw:
            start=int(p.stem.split('_')[-1])
            data=raw['states']
            for level in [0,4,16,28,34,40]:
                if start<=level<start+len(data):
                    z=unpack(data[level-start])
                    feats[f'noun{level}']=z[:,0:1]
                    if level>0:feats[f'answer{level}']=z[:,1:2]
    assert 'noun0' in feats and 'answer40' in feats and np.isfinite(scores).all()
    step('features',1,4)
    x=scores[:,:,:11]
    pred=np.where((x==x.max(-1,keepdims=True)).sum(-1)==1,x.argmax(-1),-1)
    y=np.array([r['gold'] for r in rows])
    good=pred==y
    old=np.array([rows[i]['old_fail'] for i in ids[:,0]])
    cats=defaultdict(list)
    for j,i in enumerate(ids[:,0]):cats[int(y[i])].append(j)
    profile,matches=match(feats,cats,ids,rows)
    axes=res['order']
    fwd=good[:,ids].reshape(len(axes),n,2,2).all(-1)
    assert all(int(fwd[a,:,j].sum())==res['by_language'][lang]['both'][arm]
               for a,arm in enumerate(axes) for j,lang in enumerate(('en','zh')))
    step('transfer',2,4)
    arms={k:fwd[a] for a,k in enumerate(axes)}
    out={}
    for j,lang in enumerate(('en','zh')):
        ok=arms['sham'][:,j]&arms['full'][:,j]
        lost=~arms['cut'][:,j]
        lengths=[(y[i],len(rows[i]['span'])) for i in ids[:,2*j]]
        out[lang]=dict(transfer_colour=transfer(old,lost,ok,[(z,) for z,l in lengths]),
              transfer_stratified=transfer(old,lost,ok,lengths),rescued=int((ok&lost&arms['keep'][:,j]).sum()),
              control_rescued=int((ok&lost&arms['randkeep'][:,j]).sum()),
              lost=int((ok&lost).sum()),both_correct=int(ok.sum()))
    group={k:int(v.all(1).sum()) for k,v in arms.items()}
    combo=arms['sham'].all(1)&arms['full'].all(1)
    losses=~arms['cut']&combo[:,None]
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(ROOT/'models/hf/Qwen3-14B/tokenizer.json'))
    top_words={}
    for j in range(4):
        top_words[str(j)]=Counter(tok.decode([int(scores[0,i,11])]) for i in ids[:,j]).most_common(8)
    selected=[]
    for index,g in enumerate(ids):
        selected.append(dict(fid=rows[g[0]]['fid'],noun=rows[g[0]]['noun'],label=cfg['colors'][y[g[0]]],
             old_cut_fail=bool(old[index]),correct_by_arm={k:v[index].tolist() for k,v in arms.items()},
             matches={k:v[:,index].tolist() for k,v in matches.items()}))
    step('case report',3,4)
    details=[]
    for i,r in enumerate(rows):
        obs=dict(case_id=r['case_id'],noun=r['noun'],lang=r['language'],frame=r['frame'],query=r['query'],
             group_gold=cfg['colors'][y[i]],base_winner=(cfg['colors'][pred[0,i]] if pred[0,i]>=0 else 'tie'),
             token=tok.decode([int(scores[0,i,11])]),top1=int(scores[0,i,11]),base_margin=float(x[0,i,y[i]]-np.delete(x[0,i],y[i]).max()),arm_hits=good[:,i].tolist())
        print(json.dumps(obs,ensure_ascii=False),file=f)
        if r['purpose']=='part':details.append(obs)
    save(OUT/'profile.json',dict(objects=selected,parts=details))
    repeats=[]
    for key,rest in itertools.groupby(details,lambda r:(r['noun'],r['query'])):
        vals=list(rest)
        assert len(vals)==4
        repeats.append([*key,vals[0]['group_gold'],[v['base_winner'] for v in vals]])
    step('done',4,4)
    return dict(provenance=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4439,tool='p4439_audit'),per_language=out,dose_eligible_of_344=dose,
        all_four=group,clean_all=int(combo.sum()),lost_either=int(losses.any(1).sum()),lost_both=int(losses.all(1).sum()),
        recovered_all=int((losses.all(1)&arms['keep'].all(1)).sum()),geometry=profile,parts=repeats,top_words=top_words,
        caveat='Exposed objects. Old prediction frozen before acquisition. Conditional statistics and matching exploratory. Part labels researcher hypotheses only.')
def main():
    global OUT
    src=BASE/'routine-work'/sys.argv[2]
    OUT=BASE/'p4439'/'audit'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    title='无给色中英物名直读失败预测和跨名称的同色身份'
    crit=('Old cut failure preassigned. Compare overlap within jointly correct original and sham, condition on colour and on colour+span length with fixed-margin hypergeometric, 20000 draws. Cross-name cross-template matching among groups with >=3 objects; unique top-1, no post hoc layer gate. '
          'Diagnostic only. Report all-four joint counts and per-part misses, most common initial tokens. Reproduce paired primary totals per arm.')
    plan.update(title='P4439 '+title,objective=title,criteria=crit,
        hypothesis='旧问法的直读失败可预报新问法失色，中文名仍可在同色英文名中匹配。',principle='按原色分层比较匹配，并同物复核失色与恢复。',alternatives='题型、语言、名字长短和类别捷径。',
        analysis=dict(method_version='p4439-audit-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4439-audit-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','不重跑模型，在跨名称原场中核对旧预测、同色匹配、全词表输出与同物交集。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl','native-index.json','read-compact.npz']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        index=read(src/'native-index.json')
        for name,meta in index['originals'].items():
            assert file_sha(src/name)==meta['sha256']
        with np.load(src/'read-compact.npz') as copy, np.load(src/'read.npz') as raw:
            assert set(copy.files)==set(raw.files)-{'final','b39'}
            assert all(np.array_equal(copy[k],raw[k]) for k in copy.files)
        with (OUT/'case_results.jsonl').open('w',encoding='utf8') as f:
            report=review(src,f)
        json.dumps(report,allow_nan=False)
        status='completed'
    except BaseException:
        report=dict(error=traceback.format_exc())
        print(report,flush=True)
        raise
    finally:
        step(status,1,1)
        save(OUT/'conclusion.json',report)
        roles={'protocol.json':'protocol','questions.json':'questions','test.py':'script','reproducibility.json':'reproducibility',
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','profile.json':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report.get('lock',report),ensure_ascii=False)[:8000])
        save(OUT/'server-receipt.json',receipt)
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
