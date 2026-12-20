"""P4525 offline. New dual names for within-genus reference contrasts. No editing."""
from p4524_audit import *
from plant_organ_color import field as field25
import p4515_references as sources25
import p4521_capture as gpu25
R25=R24.parent/'p4525';N25=R25/'roster';G25=R25/'capture';D25=G25/'local'
V25=R25/'behavior';C25=R25/'contrast';Q25=R25/'identity'
H24='eb5bf7f23e1a05ca3f9c41acbe34af26d11e1645aff3dbee9e15df69f31d7316'
SPEC25=dict(question='P4524 found no mixed-color genera on the 480. Can two names of each of two species retrieve distinct fresh flower references? Separate absolute answers, orientation of relative contrasts, and independent identification. Qwen3-14B only, local natural existing English flower frames 2,4 with identical suffix. No parameter or activation intervention.',
 eligibility='USDA accepted species binomials. Direct recorded whole-flower facts by exact name from KO, NHM, AusTraits, NCSU. Require one basic hue across available records, no count ties/minority. Reject ambiguous or color-cued tested labels, previous right-padded panels, contradictory alternative scientific records. Tag unverified single fields separately. Prefer disjoint tokens. Never select on behavior. Historical alternative is a USDA relation only, not proof of familiarity. Fruit leads only.',
 scope='CPU stage <=900s. Disk peak plan 8 GiB with 20 GiB reserve. One BF16 GPU job <=1200s, <=2560 fresh questions plus 16 anchor replays. Gate before GPU: >=20 mixed genera, >=10 families, no prior rendered questions reused. Discovery vs evaluation by whole family; previously exposed species/families are not called blind. Freeze before capture. New sample not a population estimate.',
 decision='Original model unique top token in frozen color groups. For any mechanism claim require both plants correct for all names and orders in >=20 disjoint genera and >=10 families of stronger references, and both names/token-disjoint + family replication. Separately test genus-conditioned reference permutations and paired retrieval. No edit if weak. Stop on anchor, format or source failure. Secondary analyses descriptive.')
@lru_cache(None)
def prior25():
    check_write(R25,8*2**30)
    q=prior24()
    p=read(R24/'audit.json')
    need(file_sha(R24/'audit.json')==H24 and all(file_sha(HERE/k)==h for k,h in p['code'].items()),'parent')
    need(all(check24(R24/k)==h for k,h in p['stages'].items()),'prior24 inventory')
    need(file_sha(inv.p.F)==sources25.SPEC['source']['KO'],'KO');inv.nh.check(inv.nh.F.read_bytes())
    keys=read(A16/'offline_plan.json')['spec']['sources']
    need(len(roster16mod.extra)==6 and all(file_sha(k)==keys[str(k.relative_to(R15.parent))]for k in roster16mod.extra),'AusTraits')
    need(file_sha(grid.parent.MDL/'tokenizer.json')==q['snapshot']['hashes']['tokenizer.json'],'tokenizer')
    return q

def check25(r):
    d=r/'local';v=read(d/'index.json');p=read(r/'offline_plan.json')
    need(v['state']=='completed' and v['plan']==file_sha(r/'offline_plan.json')==digest(p) and p['parent']==H24,'receipt')
    need(all(file_sha(HERE/k)==v for k,v in p['code'].items()) and src.inventory(d)==v['files'],'inputs '+r.name)
    return file_sha(d/'index.json')

def plan25(q,fn,spec,deps=(),code=()):
    return dict(phase=4525,scope=MODE15,receipt=None,spec=SPEC25,detail=spec,snapshot=q['snapshot'],design=q['design'],parent=H24,
      runner=[platform.python_version(),np.__version__,scipy.__version__],inputs={r.name:check25(r)for r in deps},
      code={k:file_sha(HERE/k) for k in ['p4525_base.py',Path(fn).name,'plant_organ_color.py','p4515_references.py','p4464_material.py',*code]})
def stage25(root,calc,spec,deps=(),code=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'verify parent',flush=True)
    q=prior25();p=plan25(q,calc.__code__.co_filename,spec,deps,code)
    d,ix=begin16(root,p,first)
    try:
        log=cpu_log(d) if first else lambda *a:None
        log('start',0,1)
        with threadpool_limits(limits=3):
            res,rows,summary=calc(q,log)
            if first:save(d/'conclusion.json',res)
            need(read(d/'conclusion.json')==res,'conclusion')
            csv16(d,'cases.csv',rows,first);csv16(d,'pairs.csv',summary,first)
        log('done',1,1);ix['state']='completed'
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),root.name,first,len(rows),len(summary),check25(root),flush=True)
def templates25():
    rows=read(OD/'questions.json')
    return [rows[0],rows[4]]
def history25():
    texts=set();labels=set()
    for d in [DG,OD,D16,RD,D21,D24]:
        for row in read(d/'questions.json'):
            texts.add(row['text'])
            for key in ('noun','taxon','common'):
                if row.get(key):labels.add(inv.mat.canon(row[key]))
            for v in row['text'].splitlines():
                if re.fullmatch("[A-Za-z][A-Za-z' -]{1,58}",v):labels.add(inv.mat.canon(v))
    for row in read(OD/'pilot.json'):texts.add(row['text'])
    return texts,labels
def stats25(rows):
    z=defaultdict(Counter)
    for v in rows:z[v['family'],v['genus']][v['color']]+=1
    mixed=[g for g,c in z.items()if len(c)>1];eq=[g for g,c in z.items()if max(c.values())>1]
    return dict(n=len(rows),genera=len(z),families=len({g[0]for g in z}),different=sum((sum(c.values())**2-sum(t*t for t in c.values()))//2 for c in z.values()),
        mixedGenera=len(mixed),mixedFamilies=len({g[0]for g in mixed}),same=sum(sum(t*(t-1)//2 for t in c.values())for c in z.values()),sameGenera=len(eq))
