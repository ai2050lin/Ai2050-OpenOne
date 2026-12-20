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


def review(src,f):
    q=read(src/'questions.json');cfg=q['design'];rows=q['cases']
    n=cfg['size']
    assert n==86 and cfg['frames']==2 and len(rows)==400
    ref=read(src/'conclusion.json')
    assert ref['primary_valid']
    with np.load(src/'primary.npz') as z:
        scores=z['scores']
        heads=np.concatenate([unpack(z['head_'+str(b)]) for b in (28,29,30,32)],1)
        feats={'heads':heads,'b32':unpack(z['head_32']),'units':unpack(z['b34']),'score':scores[0,:,:11]}
        d={k:unpack(z[k]) for k in z if k.startswith('dose')}
    for g in range(100):
        r=rows[4*g:4*g+4]
        assert len({(s['fid'],s['query']) for s in r})==1
        assert [(v['language'],v['frame']) for v in r]==[('en',0),('en',1),('zh',0),('zh',1)]
    names=[r['noun'] for r in rows[::4]]
    colors=cfg['colors']
    expected=np.array([r['gold'] for r in rows])
    raw=scores[:,:,11].astype(int)
    first=np.array([[j in cfg['choices'][g] for j,g in zip(a,expected)] for a in raw])&(scores[:,:,13]>scores[:,:,14])
    order=ref['order']
    both=first.reshape(len(order),100,2,2).all(-1)
    assert all(int(both[k,:86,j].sum())==ref['by_language'][lang]['top'][arm] for k,arm in enumerate(order) for j,lang in enumerate(('en','zh')))
    arm=dict(zip(order,both))
    base=arm['full']&arm['sham']
    rescue={}
    for j,name in enumerate(('en','zh')):
        affected=base[:86,j]&~arm['cut'][:86,j]
        rescue[name]=dict(eligible=int(base[:86,j].sum()),lost=int(affected.sum()),
             restored=int((affected&arm['keep'][:86,j]).sum()),control=int((affected&arm['randkeep'][:86,j]).sum()))
    step('scores',1,3)
    # Reproduce predeclared one-row selector with no test-set centring or threshold fitting.
    tab={};ind={};curves={}
    for key,h in feats.items():
        x=h.astype(float)
        for sz in (86,100):
            study=key+str(sz)
            train=x[:sz*4:4]
            gram=train@train.T
            w=train.T@np.linalg.solve(gram+np.eye(sz)*(.01*np.trace(gram)/sz),np.eye(sz))
            w/=(train*w.T).sum(1)
            y=(x@w).reshape(100,4,sz)
            curves[study]=y
            selected=[]
            for j in range(sz):
                response=y[:,:,j]
                own=np.array(names)==names[j];own[j]=False
                others=np.arange(100)!=j
                weak=response[j,1:].min()
                peak=response[others].max()
                whole_peak=response[np.arange(100)<86 if j>=86 else (np.arange(100)<86)&others].max()
                inpart=response[own].max() if own.any() else None
                selected.append(dict(target=names[j],scope=rows[j*4]['query'],weakest=float(weak),other_peak=float(peak),
                       whole_peak=float(whole_peak),same_noun_peak=None if inpart is None else float(inpart),
                       separated=bool(weak>peak),fixed=bool(weak>.5 and peak<.5)))
            ind[study]=selected
            for group,items in [('whole',selected[:n]),('part',selected[n:])]:
                if not items:continue
                sub=[r for r in items if r['same_noun_peak'] is not None]
                tab[study+'_'+group]=dict(n=len(items),sep=sum(r['separated'] for r in items),fixed=sum(r['fixed'] for r in items),
                   whole_sep=sum(r['weakest']>r['whole_peak'] for r in items),
                   same_n=len(sub),same_pass=sum(r['weakest']>r['same_noun_peak'] for r in sub))
    step('selectivity',2,3)
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(ROOT/'models/hf/Qwen3-14B/tokenizer.json'))
    for i,r in enumerate(rows):
        j=i//4
        print(json.dumps(dict(case_id=r['case_id'],noun=r['noun'],part=r['query'],language=r['language'],label=colors[r['gold']],
            token=tokenizer.decode([int(raw[0,i])]),top_match=first[:,i].tolist(),
            self_score={k:float(v[j,i%4,j]) for k,v in curves.items() if j<v.shape[2]}),ensure_ascii=False),file=f)
    save(OUT/'profile.json',dict(arms=order,selectors=ind,rows=[r['case_id'] for r in rows[::4]]))
    parts={str(j):[names[j],rows[j*4]['query'],int(first[0,4*j:4*j+4].sum())] for j in range(86,100)}
    step('done',3,3)
    return dict(provenance=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4439,tool='p4439_bound'),
        four={k:int(v[:86].all(1).sum()) for k,v in arm.items()},rescue=rescue,
        parts=parts,selectors=tab,limits='Exposed objects, same part phrase across frames, few identities. Threshold .5 frozen; separability optimistic. No new weights. Whole-name readout tested against all queries including part training prompts. First token only.')
def main():
    global OUT
    src=BASE/'routine-work'/sys.argv[2]
    OUT=BASE/'p4439'/'bounds'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    title='首词条件下从物名到部位的区分能力和恢复作用'
    crit=('Diagnostic only. Full vocab unique top-1 must be the expected colour token. Evaluate both names in each frame. Intersect split and vanilla baseline before recovery. Compare English single-frame ridge (lambda=.01 mean diagonal) trained to recognize whole names vs all 100 queries incl 14 part hypotheses. Full protection includes trained and untrained other questions incl same noun. Fixed threshold .5 and optimistic strict gap.')
    plan.update(title='P4439 '+title,objective=title,criteria=crit,
        hypothesis='既有八头能否同时把同色物体和同物其他部位分开。',principle='按首词恢复和同物分离交叉核对，不泛化到权重修改。',alternatives='同一部位短语复现、校准偏差或词面竞争。',
        analysis=dict(method_version='p4439-bounds-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4439-bounds-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','首词形式更正后联合审计跨名称颜色、八头对同物部位的外溢与保护边界。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl','primary.npz']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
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
