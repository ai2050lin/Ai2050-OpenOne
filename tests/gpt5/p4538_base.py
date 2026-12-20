"""P4538. Recoverability of item-specific contrasts after cancellation of shared flower-color preferences."""
import p4524_base
from p4537_audit import *
R38=R37.parent/'p4538';S38=R38/'sources';M38=R38/'register';P38=R38/'pairs';G38=R38/'geometry'
H37='81c667102cdbfe4e97afd4cad55f1d78b051507fe4f02c1a761220c4d3f443e4'
SPEC38=dict(scope='Flower-only local analysis. Qwen3-14B BF16 exposed P4534-37 scores. No center, GPU, new questions, intervention, weight edit, new layer selection, offset tuning or lockbox access. Training and evaluation families remain separate. Old material for discrimination and falsification, never independent evidence.',
  sources='Revisit the full union of fresh, eligible 2+1 and 2+2 species under P4537 naming. Check all usable synonyms, direct flower and all recorded floral color components including labellum, flower-name conflicts, taxonomy, known qualifiers, and independent reference coverage. A taxon row without flower observation is not a second source. Exclude possible conflicting morphology from robust tier, do not use parts to infer whole hue. Prioritize 27 genera, keep fresh versus family-external explicit, use >=20 genera and >=10 families only as minimum plus paired power.',
  question='A shared color preference may mask smaller individual differences in the first choice. Test whether continuous 11-color outputs, without the target names of the colors or the labels, can (i) recover both registered colors of two plants, (ii) group 4 species by color, (iii) recover the full assignment among all 330. Absolute answers, relative contrast, grouping and exact assignment are different. Never silently substitute a known pair of hues for an unknown answer.',
  pair='Primary fixed held 4308 pairs. Simultaneous win in both question orders per register: predict the most positive and most negative component of the centered score difference as directed hues. No access to target labels. Compare same cells on raw output winners, spelling-only fit from development, and transported residuals. Evaluate single queries, both orders, and both registers separately. Compare within-genus permutations retaining all 4 observed profiles. No search. Condition on frozen metadata only.',
  quartet='Same 149777 held quartets, weight each registered hue pair per genus equally then each genus, bootstrap 4000 families. Unlabeled 2+2 grouping from centered 11-score Euclidean distance. Compare P4537 top equality, spelling-only, residuals, matched random chance 1/3, full 330-way assignment and oracle-known hue cases. Ties within 1e-7 fractional only for three-way grouping, otherwise fail. Shuffle row identities before tie-sensitive decisions or prove invariance. No oracle use in the main rules.',
  gate='No new factual confirmation from exposed sets. For retention as exploratory item signal, require both name views to outperform the two simple controls (spelling and top score) and linked null by 5pp each with paired family 95% lower above 0. For strict pair use group winner as raw top. Diagnostics also show lexical residuals, no-white-yellow and strict support, independent of primary. Always report power and effective sample. No claims of absence from failure.',
  resource='D: <=2GiB additional with 20GiB reserve. CPU <=3 threads, <=1200s per stage. Fresh parent hashes.')
@lru_cache(None)
def prior38():
    check_write(R38,2*2**30);q=prior37();a=read(R37/'audit.json')
    need(file_sha(R37/'audit.json')==H37 and a['parent']==H36 and a['snapshot']==q['snapshot']['model_snapshot'],'parent37')
    need(all(file_sha(HERE/k)==v for k,v in a['code'].items())and all(check37(R37/k)==v for k,v in a['stages'].items()),'stages37')
    need(a['failed']==file_sha(R37/'grouping/local/index.json')and paths35()==book(U37)['raw'],'source')
    return q
def check38(root):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(p['parent']==H37 and ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p),'plan')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items())and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan38(q,fn,spec,deps=(),files=()):
    return dict(phase=4538,scope=MODE15,receipt=None,parent=H37,design=q['design'],snapshot=q['snapshot'],
        runner=[platform.python_version(),np.__version__,scipy.__version__],spec=SPEC38,detail=spec,
        inputs={k.name:check38(k)for k in deps},code={s:file_sha(HERE/s)for s in ['p4538_base.py',Path(fn).name,'p4537_audit.py','p4537_base.py','p4536_audit.py','p4536_base.py','p4535_audit.py','p4535_base.py','p4534_base.py','p4516_base.py',*files]})
def stage38(root,calc,spec,deps=(),files=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior38();p=plan38(q,calc.__code__.co_filename,spec,deps,files)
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
    print(parent.now(),root.name,first,len(cases),len(rows),check38(root),flush=True)
