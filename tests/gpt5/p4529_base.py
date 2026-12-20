"""Offline flower identity, controlled single-target alias changes, no fitting on evaluations."""
import p4524_base
from verify_p4528_isolate import *
R29=R28.parent/'p4529'
M29=R29/'material';G29=R29/'grid';D29=R29/'drift';T29=R29/'trajectory';P29=R29/'forecast';W29=R29/'guard'
ISO29='829c9530eaba7e44876b3d52bcde8d30bf36957722dfeab4701d50320ab46d68'
SPEC29=dict(
 scope='Qwen3-14B frozen P4528, English flower no color supplied. Existing P4516 forms 2/4 only, scientific and common plus the P4524 primary 164 historical synonyms, each linked to a species. Check every further synonym of those owners separately, name records not new species. Exposed. No new forward, no center, no edits. CPU <=1200s per stage 3 threads, <=4 GiB new, reserve 20 GiB.',
 contrast='Single target name swap in fixed 1776. Cross scientific register version (existing/historical) x order x common order. No roster replacement except target. Both directions. Primary fixed scale P4528; original correction and lexical controls. Require every original documented rank. Tie within 1e-7 against target. Distinguish true-minus-hardest gap, and the signed change holding the old rival fixed with residual winner switch. Same gallery, same rival for pure order effect. Report six-correct and complement, all 164 and all extra names. Whole family 4000 paired draws. Retain full rank, no lower threshold.',
 theory='If current name-invariant identity dominates, target name change at fixed question layout should not move margin more than a layout change of the same string. Primary direction scientific to common. Compare mean absolute margin shifts per subject, average layouts. Main contrast alias minus order using one fixed common order at a time, averaging both. Compare paired 95% CI and raw correction; reverse also report. Frozen scoring offsets per register and order. No causal claim. No refit or threshold selection.',
 native='Trace 41 boundaries on existing 3x2 snapshots. Use opposite-position comparisons of names only after available. Measure question-end and separator, plus name-end, physical invisible control at PN flower position. Compare same-species to within-genus and same-reference within-genus alternatives for both scientific names to one common gallery. Include all coordinates. Filtered pools are explanatory only. Also test whether name shift persists after projecting direct palette directions at fixed lengths. A close state alone cannot establish a shared address.',
 prediction='Predict wrong selections within same-reference and full roster from observable lexical and state scores before end of computation, no target indices/competitor subset labels supplied at inference. Frozen partition of species by family for analysis only. Use P4526 155 outside evaluation families where fitting is needed. Frozen P4523 64 guard products and P4526 signed regression through hs[27], hs[33], same input and other-name controls. Gate: sufficient support >=20 genera and 10 families, >=20 events, stable unique hit plus natural behavior, no losses, >=.90 recall with <=5% alarms, must beat simpler baseline. For exploration only even on pass.')
@lru_cache(None)
def prior29():
    check_write(R29,4*2**30);q=prior28()
    need(file_sha(R28/'audit.json')==HEAD and check28(Y28)==ISO29,'history')
    a=read(R28/'audit.json')
    need(all(check28(R28/k)==v for k,v in a['stages'].items())and
        all(file_sha(HERE/k)==v for k,v in a['code'].items()),'parent lineage')
    return q
def check29(root):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(p['parent']==[HEAD,ISO29] and ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p),'receipt')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items())and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def stage29(root,calc,spec,deps=(),files=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior29()
    p=dict(phase=4529,scope=MODE15,receipt=None,parent=[HEAD,ISO29],design=q['design'],snapshot=q['snapshot'],
        runner=[platform.python_version(),np.__version__,scipy.__version__],spec=SPEC29,detail=spec,
        inputs={k.name:check29(k)for k in deps},code={s:file_sha(HERE/s)for s in ['p4529_base.py',Path(calc.__code__.co_filename).name,'verify_p4528_isolate.py','p4526_repanel.py','p4527_mechanism.py','p4516_data.py',*files]})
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
    print(parent.now(),root.name,first,len(cases),len(rows),check29(root),flush=True)

def samples29():
    return readcsv16(M29),panel28(M29)
def groups29(m):
    z=m['six'];i=np.arange(len(z));j=i<164
    return dict(primary=j,six=j&z,rest=j&~z,extra=~j)
def weights29(r,mask):
    f=draw14([x['family']for t,x in enumerate(r)if mask[t]])
    return f/f.sum(1,keepdims=True)
def report29(rows,mask):
    x=[v for k,v in enumerate(rows)if mask[k]]
    return dict(n=len(x),species=len(set(v['code']for v in x)),families=len(set(v['family']for v in x)),genera=len(set(v['genus']for v in x)))
