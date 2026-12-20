"""P4533. Predict failure across changes of both target and competing name, offline."""
import p4524_base
from flower4532_recurrence import *
R33=R32.parent/'p4533';M33=R33/'map';A33=R33/'surfaces';F33=R33/'forecast';E33=R33/'outcomes'
S33=R33/'score';L33=R33/'layers';D33=R33/'diagnose'
HASH33='cf9c5df4b74ecdea0b3a3b11c30e3e9e2baf802dfb35b9ba75c03b9a3635083f'
SPEC33=dict(
 population='Qwen3 14B BF16, English flower prompts without explicit answer, two orders. P4532 data already explored. 89 development vs 75 old test targets. 767 vs 1000 backgrounds. Disjoint families. No external access, no new validation or weight update.',
 question='Which background species most excites the fixed P4532 native external selector after a name change? Distinguish predictable retrieval confusions, a known negative atlas, the unseen positive and true model behavior. No per-entity, test-family, color or query-index features.',
 avoid='Do not read any target held name values to forecast its own score. No second name of an evaluated background species in its predictor. Each role is a separate forecast. Use only allowed subslices of cached arrays. Predictions committed before extracting evaluation outcomes. Support in P4532 always two names, self queries excluded. Direct scoring on the exact negative inputs is an algebraic control, not prediction.',
 primary='Fixed selector native with reject competition, taking max over two orders on the UNSEEN other name of every background species. Predict strongest rival from the opposite view, both directions, in each of three rotations. Paired top1 per species averaged over six panels. Count joint top1 for all six, hit at five, harmful hits and performance with multiple congeneric alternatives. Unique winners >1e-7 log difference, exact tie at rank cutoff not credited. Explicit identity and true labels for scoring only. If ties in truth give no credit.',
 method='Shared coefficients within each rival direction, 3 target folds pooled, L2=10 on standardized coefficients for conditional multinomial loss, dev only. Main pooled predictor with spelling, spans, heads, gates, visible competition, local crowding and apparent frequency. Compare visible native carry, spelling, mean, taxonomic control (privileged), and lexical learner. No threshold search. Require +5 pp top1 paired with lower family 95% >0 vs all, no zero-gain direction or drop within congeneric alternatives. Failure blocks promotion.',
 positive='Predict held positive low log probability and true worst order color margin separately using only agreement between references and visible competitor summary. Fixed ridge penalty 10. Compare cell dev median, lexical evidence and neural support signals, no other roles as features. Unit of comparison one test species, 4000 family draws seed 4475. MAE gain >=5% with CI >0 vs constant and spelling for both tasks. Report simple alternatives.',
 layers='For background change compare name end, joint and last over hs0..34, pooled reference agreement to visible other species. Select by development only. Test on exact same panel of withheld opponent names and same-genus rivals; separate native correlations from original flower margins. Secondary, not evidence for edit.',
 resource='CPU only 3 threads. P4531 native fields read-only. <=3 GiB added on D: with policy reserve. <=1200s per stage. No center or online service, no activity on sealed 3 families/8 species.')
@lru_cache(None)
def prior33():
    check_write(R33,3*2**30);q=prior32()
    a=read(R32/'audit.json');v=read(R32/'supplement.json');e=read(R32/'recurrence.json')
    need(file_sha(R32/'recurrence.json')==HASH33 and e['parent']==file_sha(R32/'supplement.json')==BASE32 and
        v['parent']==file_sha(R32/'audit.json')==PARENT32 and a['parent']==HASH32 and
        e['code']==file_sha(HERE/'flower4532_recurrence.py')and v['code']==file_sha(HERE/'flower4532_bounds.py'),'chain')
    need(check32(V32)==v['stage']and check32(O32)==e['stage'] and all(file_sha(HERE/f)==h for f,h in a['code'].items())
         and all(check32(R32/k)==h for k,h in a['stages'].items()),'index')
    return q
def check33(root):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(p['parent']==HASH33 and ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p),'plan')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items())and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan33(q,fn,spec,deps=(),files=()):
    return dict(phase=4533,scope=MODE15,receipt=None,parent=HASH33,design=q['design'],snapshot=q['snapshot'],
        runner=[platform.python_version(),np.__version__,scipy.__version__],spec=SPEC33,detail=spec,
        inputs={k.name:check33(k)for k in deps},code={s:file_sha(HERE/s)for s in ['p4533_base.py',Path(fn).name,'p4532_audit.py','flower4532_recurrence.py','p4532_transfer.py','p4532_base.py','flower4532_bounds.py',*files]})
def stage33(root,calc,spec,deps=(),files=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior33();p=plan33(q,calc.__code__.co_filename,spec,deps,files)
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
    print(parent.now(),root.name,first,len(cases),len(rows),check33(root),flush=True)


def panels33(m,side):
    return (m[side+'Targets'],m[side+'Rivals'])
def family33(ids):
    rows=readcsv16(M31)
    w=draw14([rows[i]['family']for i in ids])
    return w/w.sum(1,keepdims=True)
SIDES33=['development','evaluation']
def cell33(k,v):return 2*k+v
