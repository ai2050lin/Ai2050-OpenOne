"""P4536. Audit independent flower-name leads and the continuous within-color contrast."""
import p4524_base
from p4535_audit import *
R36=R35.parent/'p4536';W36=R36/'lexicon';Q36=R36/'supply';M36=R36/'panel';F36=R36/'forecast'
H35='38e298a378a21ddbb5e5ea5c0e1d0dd4ad7896797f01952b431bb2722097fc14'
SPEC36=dict(scope='Only flower color. Local and offline. No center, no new prompt, GPU, intervention or model edits. P4535 had 4 historical genera at multi-table grade. Check new WordNet leads separately, never merge glosses into primary references. Preserve original family mask. Old Qwen3-14B BF16 scores are exposed, engineering diagnosis not independent evidence.',
 supply='Exact accepted USDA name in plant noun sense; separately mark conflicts, alternate names and direct simple whole flower color phrases. Never infer from other parts. Count additional leads with no color-cue or token-overlap among the 3 names by view. Family outside P4534, unasked in indexed history, old multi-source grade and independent verification needed before expansion. No substitution of glosses for independent field observations. Require >=20 genera and >=10 families, within-family power separately.',
 panel='Frozen P4534 real queries. All same-genus A and B share hue c and C has hue d != c. Require each of three pairs cross-name token-disjoint, both name variants distinct, absence of direct cues, no known gymnosperms or UTAM. Hold out entire families as P4534. No score-conditioned selection. Diagnostics include strict word-cue, strong, multiple tables, conservative, low lexical overlap, no white vs yellow and alternate labels; no promotion from shortfalls. Measure natural original feasibility before grading forecasts.',
 test='Single-view P4534 profiles are frozen without reference attributes. x_i = group(c) minus group(d). D=x_A-x_B tests same-label exchange; H=(x_A+x_B)/2-x_C tests between colors. Both orders must predict sign, ties at 1e-7 fail. Also require right C ranks w.r.t. BOTH A and B. Report MAE vs zero, original/swapped assignments and complete three-plant order. Per genus average unique (AB,d) then equal genus, 4000 family bootstrap draws. Primary pooled vs letters, carry and output. Need both directions >=5pp joint sign advantage and >=5% MAE gain vs controls incl zero with paired 95% lower positive, plus strong support and independent replication. No searching for layers or thresholds.',
 controls='Same-name other order is privileged. Counterfactual exchange in predicted scores only. P4535 binary same-winner successes are not identity. Evaluate conditional transfer beyond genus and same-hue bias, an unrelated hue contrast, tie-preserving chance, per-genus dependence and power. Preserve all failures. No causal inference.',
 budget='CPU <=3 threads, <=1200s/stage, D disk <=2GiB above reserve. Frozen plans, verified inputs and outputs.')
@lru_cache(None)
def prior36():
    check_write(R36,2*2**30);q=prior35();a=read(R35/'audit.json')
    need(file_sha(R35/'audit.json')==H35 and a['parent']==H34 and a['snapshot']==q['snapshot']['model_snapshot'],'parent35')
    need(all(file_sha(HERE/k)==v for k,v in a['code'].items())and all(check35(R35/k)==v for k,v in a['stages'].items()),'stages35')
    return q
def check36(root):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(p['parent']==H35 and ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p),'plan')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items())and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan36(q,fn,spec,deps=(),files=()):
    return dict(phase=4536,scope=MODE15,receipt=None,parent=H35,design=q['design'],snapshot=q['snapshot'],
        runner=[platform.python_version(),np.__version__,scipy.__version__],spec=SPEC36,detail=spec,
        inputs={k.name:check36(k)for k in deps},code={s:file_sha(HERE/s)for s in ['p4536_base.py',Path(fn).name,'p4535_audit.py','p4535_base.py','p4534_base.py','p4516_base.py',*files]})
def stage36(root,calc,spec,deps=(),files=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior36();p=plan36(q,calc.__code__.co_filename,spec,deps,files)
    d,ix=begin16(root,p,first)
    try:
        log=cpu_log(d)if first else lambda *a:None
        log('start',0,1)
        with threadpool_limits(limits=3):
            result,cases,rows=calc(q,log)
            if first:save(d/'conclusion.json',result)
            need(read(d/'conclusion.json')==result,'conclusion')
            csv16(d,'cases.csv',cases,first);csv16(d,'pairs.csv',rows,first)
        log('done',1,1);ix['state']='completed'
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),root.name,first,len(cases),len(rows),check36(root),flush=True)
