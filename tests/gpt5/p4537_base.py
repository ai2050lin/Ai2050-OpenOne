"""P4537. Reconcile color sets before scoring. No new model runs, center access, or edits."""
import p4524_base
from p4536_audit import *
R37=R36.parent/'p4537';A37=R37/'evidence';L37=R37/'labels';M37=R37/'roster'
T37=R37/'tokens';B37=R37/'bound';C37=R37/'contrast'
H36='f4bb67600679cb37e57d2d62e5c53babbfc284aa44d4bdb526b21749a6e07b62'
SPEC37=dict(scope='Only flower colors without explicit cues. Reuse Qwen3-14B BF16 P4534-36 and botanical sources. Exposed families for falsification only. Preserve P4527 three-family exclusion. No new prompts, GPU, center, model intervention or edits. Local only.',
 reference='Audit the exact fields, geographic or stage qualifiers and majority tails before inspecting outcomes. Primary label unchanged. Alternative finite lists from whole-flower fields, separate reported multicolor from conflict across tables. Ignore unreported tail colors. Keep synonyms, parts, coarse categories, lexical glosses and unconstrained alternatives out of factual recoding. Track coverage by source, exposure, genus and family. Do not upgrade independent eligibility from table count.',
 supply='Apply P4535-36 names and P4527 exclusions. Report new, outside historical families, and both. Clean same-genus AB same color or identical set, C or EF strictly disjoint. No conditioning on model output. Require >=20 genera and >=10 new families plus actual independent observations and paired power for 5pp. No evaluation on reserved identities.',
 outputs='Test old fixed panels in both development and held separately. Unaltered original unique maximum and P4535 all tied tokens with optimistic prefix completion. Score all four name by order queries jointly. For different colors require disjoint answer sets on both sides. AB and EF must share within-pair allowed sets for matched designs. Distinguish original evidence, explicit finite sets, extended diagnostic sources, free label oracle and arbitrary sets. Oracle adapts per group, never counts as fact or edit. No tuning on exposed panels.',
 diagnosis='Find the minimum errors which cannot be repaired by changing labels. Count matched item and genus support. Compare one-name/two-order and two-name/one-order controls to full. Distinguish inconsistency within names, disagreement between names, common answers and impossibility. No new layer selection. Keep exact negatives and failed conditions.',
 budget='CPU three threads up to 1200s per stage. D: free >=20 GiB after 2 GiB budget. No service access or remote registration.')
@lru_cache(None)
def prior37():
    check_write(R37,2*2**30);q=prior36();a=read(R36/'audit.json')
    need(file_sha(R36/'audit.json')==H36 and a['parent']==H35 and a['snapshot']==q['snapshot']['model_snapshot'],'parent36')
    need(all(file_sha(HERE/k)==v for k,v in a['code'].items())and all(check36(R36/k)==v for k,v in a['stages'].items()),'stages36')
    return q
def pack37(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def bit37(name):return 1<<inv.HUES.index(name)if name in inv.HUES else 0
def hues37(mask):return '|'.join(k for k in inv.HUES if mask&bit37(k))
def check37(root):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(p['parent']==H36 and ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p),'plan')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items())and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan37(q,fn,spec,deps=(),files=()):
    return dict(phase=4537,scope=MODE15,receipt=None,parent=H36,design=q['design'],snapshot=q['snapshot'],
        runner=[platform.python_version(),np.__version__,scipy.__version__],spec=SPEC37,detail=spec,
        inputs={k.name:check37(k)for k in deps},code={s:file_sha(HERE/s)for s in ['p4537_base.py',Path(fn).name,'p4536_audit.py','p4536_base.py','p4535_audit.py','p4535_base.py','p4534_base.py','p4516_base.py',*files]})
def stage37(root,calc,spec,deps=(),files=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior37();p=plan37(q,calc.__code__.co_filename,spec,deps,files)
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
    print(parent.now(),root.name,first,len(cases),len(rows),check37(root),flush=True)
