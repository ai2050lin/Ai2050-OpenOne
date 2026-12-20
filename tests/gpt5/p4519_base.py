"""P4519. Frozen local follow-up to P4518. No additional task domains."""
from p4518_controls import *
BASE19=BASE18.parent/'p4519'
G19=BASE19/'capture';D19=G19/'local';L19=BASE19/'lookup';A19=BASE19/'attention'
J19=BASE19/'jacobian';T19=BASE19/'transfer'
P18HASH='0b8cf26ab590b0c023dbacb7823b979921c03ba1abaee53daddc7aa10e44bec2'
def prior19():
    check_write(BASE19,6*2**30)
    q=prior18()
    need(file_sha(BASE18/'audit.json')==P18HASH,'P4518')
    a=read(BASE18/'audit.json')
    need(all(file_sha(HERE/k)==v for k,v in a['code'].items()),'previous')
    for k,v in a['stages'].items():need(check18(BASE18/k)==v,k)
    return q
SPEC19=dict(question='Does B29 H14/H10 identify the correct individual under a second plant name, and what do these heads send to the preselected B34 up rows? No visible color, English flowers only. CPU analysis + serial local CUDA Qwen3-14B for missing QKV and local VJP. No remote access.',
 cohort='Pre-exposed P4518 split by family 163 discovery, 453 evaluation. No target answers for lookup. Opposite layout only, average two directions, within species then genus, 4000 family draws. No blind claims; need 20 genera and 10 families for interpreting gains. 369 earlier alternatives include synonyms and vernacular. Report study dependence.',
 lookup='Query scientific name only -> common or common -> scientific. One independent nearest by centered cosine, no peer contrast. All 453 gallery primary; known genus secondary. Include character ngrams, actual mean embeddings, matched two other heads by joint O norm, H10, H14, old pair, hs27 and relevant subspaces. Need >.10 gain and lower>0 vs all same-budget and lexical controls in both directions for distinctive address, plus positive on unseen name variants of old taxa. Keep failures even if collisions, one hit per query, equal credit ties.',
 attention='Use actual rotated Q, K and V to measure per-position masses and additive writes pre-O for H14 and H10. Compare name, flower, prefix, other. Split paired name differences by symmetric weight and value terms after aligning by role with zero padding at role ends. Include controls for equal name length. Need relative head error <.01. Weight concentration alone cannot identify content.',
 path='Directional sensitivity only, no original intervention. Analytic final-position partials for the two B34 up inputs through B29 post-attention and B30-34; distinguish inverse RMS, linear supply and nonlinear response. Condition on recorded natural states, compare with local automatic differentiation and central differences. P4518 direct plane and null fixed. Check orthogonal fraction, opposite-layout name contrasts and held-family prediction. Require R>.10, improvement>.05 lower>0 vs direct and matched controls in both naming directions. Do not claim a causal or editable fact. Stop if identities, controls or derivative checks fail.',
 budget='One GPU serial, no parameter updates. Up to 2700s capture + 1800s partials. Disk <=6 GiB, at least 20 GiB free. No expansion of hidden-state archives. FP32 analytic checks; stored BF16 natural. CPU 900s per stage.')
def addresses19():
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    need(p==prompts17(m) and len(set(h.ravel()))==h.size,'primary')
    return m,p,h,tr,te
def archive19(root,**arrays):
    path=root/'local'/'panel.npz'
    if sys.argv[1]=='local':np.savez(path,**arrays)
    with np.load(path)as f:need(set(f.files)==set(arrays) and all(np.array_equal(v,f[k])for k,v in arrays.items()),'panel')
def check19(root,full=True):
    p=read(root/'offline_plan.json');d=root/'local';v=read(d/'index.json')
    need(v['state']=='completed' and v['plan']==file_sha(root/'offline_plan.json')==digest(p) and p['parent']==P18HASH,'receipt')
    need(all(file_sha(HERE/k)==x for k,x in p['code'].items()),'code')
    if full:need(v['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan19(q,fn,spec,deps=(),extra=()):
    return dict(phase=4519,scope=MODE15,receipt=None,snapshot=q['snapshot'],design=q['design'],parent=P18HASH,
       spec=spec,inputs={r.name:check19(r) for r in deps},code={f:file_sha(HERE/f)for f in ['p4519_base.py',Path(fn).name,*extra]},
       evidence='Pre-exposed P4516 + P4517 + P4518. No new entity, blind test, parameter change or causal intervention. All native indices zero-based. English flower only.')
def stage19(root,calc,spec,deps=(),extra=()):
    need(sys.argv[1:]in [['local'],['verify']],'action');first=sys.argv[1]=='local'
    q=prior19();plan=plan19(q,calc.__code__.co_filename,spec,deps,extra)
    d,ix=begin16(root,plan,first);log=cpu_log(d)if first else lambda *a:None
    try:
        log('start',0,1)
        with threadpool_limits(limits=3):
            result,rows,summary=calc(q,log)
            if first:save(d/'conclusion.json',result)
            need(read(d/'conclusion.json')==result,'reduction')
            csv16(d,'cases.csv',rows,first);csv16(d,'pairs.csv',summary,first)
        log('done',1,1);ix['state']='completed'
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),root.name,first,len(rows),len(summary),check19(root),flush=True)
