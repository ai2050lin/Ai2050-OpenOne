"""P4527. Scope, acquisition and decision rules fixed before any new forward pass."""
import p4524_base
from p4526_audit import *
R27=R26.parent/'p4527';N27=R27/'roster';G27=R27/'capture';D27=G27/'local'
M27=R27/'mechanism';I27=R27/'identity';Y27=R27/'color';V27=R27/'behavior';W27=R27/'guard'
H26='07e191e668789d55becdaa7843241bf5e7336075b5ebbdc4a000d113a5712fa0'
SPEC27=dict(scope='Only Qwen3-14B English flower under P4525 fixed suffix frames 2,4. Offline. Reuse P4525 roster and P4526 observed development 155 taxa. Evaluate old 428 separately. Only new, unasked taxon/common rows, both names internally token disjoint, no development family, with at least one valid congeneric competitor in the new set. No selection on responses or spelling success. Source grade not a condition for evaluating identity. Treat low-evidence color labels as exploratory. No inference about fruit maturity.',
 question='With identical suffix and true congeneric competition, can we distinguish the two names of a species beyond orthography? Does internal state improve prediction of the OTHER name score differences over lexical features? Can we anticipate off-targets of previous frozen selectors? Use original data, not edited outputs.',
 decision='No retuning or layer choice. Partition congeneric pairs by any cross-register token overlap, character assignment (cosine of binary char 2+3grams, correct, tie at 1e-7, or wrong), same vs different reference. Report all and weak spelling separately. Whole-family bootstrap 4000 equal-genus. Min 20 genera and 10 families, otherwise descriptive. Wrong/tie subsets conditioned on the truth: use for failure diagnosis only, never causal identification or unconditional significance. Fresh family and all fresh reported separately. Gates cumulative. Require replication on high-evidence congeneric pairs and stable original behavior for editing; no edit this phase.',
 budget='CPU <=900s per stage. GPU only with at least 20 genera/10 families, 20 weak spelling genera, <=5200 new questions plus 16 exact anchors. One streamed CUDA BF16 job <=1200s plus local checks, new disk <=12GiB plus reserve 20GiB. Existing formats only. No new templates or task types. No center.')
@lru_cache(None)
def prior27():
    check_write(R27,12*2**30)
    q=prior26();p=read(R26/'audit.json')
    need(file_sha(R26/'audit.json')==H26 and all(file_sha(HERE/k)==h for k,h in p['code'].items()),'parent26')
    need(all(check26(R26/k)==h for k,h in p['stages'].items()),'inventory26')
    return q
def check27(root):
    d=root/'local';p=read(root/'offline_plan.json');ix=read(d/'index.json')
    need(ix['state']=='completed' and p['parent']==H26 and ix['plan']==digest(p)==file_sha(root/'offline_plan.json'),'plan')
    need(all(file_sha(HERE/k)==v for k,v in p['code'].items()) and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan27(q,fn,spec,deps=(),code=()):
    return dict(phase=4527,scope=MODE15,receipt=None,spec=SPEC27,detail=spec,snapshot=q['snapshot'],design=q['design'],parent=H26,
        runner=[platform.python_version(),np.__version__,scipy.__version__],inputs={r.name:check27(r)for r in deps},
        code={k:file_sha(HERE/k)for k in ['p4527_base.py',Path(fn).name,'p4524_base.py','p4525_capture.py','p4526_base.py',*code]})
def stage27(root,calc,spec,deps=(),code=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior27()
    p=plan27(q,calc.__code__.co_filename,spec,deps,code)
    d,ix=begin16(root,p,first)
    try:
        log=cpu_log(d)if first else lambda *a:None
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
    print(parent.now(),root.name,first,len(rows),len(summary),check27(root),flush=True)
def mask27(rows,seq,prev):
    m=dict(a=rows);pairs=pairing21(m,range(len(rows)));i,j=pairs.T
    chars=[[grams24(r[k])for r in rows]for k in ('taxon','alias')]
    def sim(x,y):return len(x&y)/np.sqrt(len(x)*len(y))
    s,t=chars
    margin=np.array([sim(s[a],t[a])+sim(s[b],t[b])-sim(s[a],t[b])-sim(s[b],t[a])for a,b in pairs])
    same=np.array([v['color']for v in rows]);same=same[i]==same[j]
    clean=np.array([not (set(seq[a][0])|set(seq[b][0])) & (set(seq[a][1])|set(seq[b][1])) for a,b in pairs])
    kinds=np.array([r['kind']=='common'for r in rows]);clean&=kinds[i]&kinds[j]
    masks=dict(all=np.ones(len(i),bool),clean=clean,support=clean&(margin>1.e-7),weak=clean&(margin<=1.e-7),wrong=clean&(margin< -1.e-7),
        tie=clean&(abs(margin)<=1.e-7),same=clean&same,different=clean&~same,weakSame=clean&same&(margin<=1.e-7),weakDifferent=clean&~same&(margin<=1.e-7))
    for key in ('strong','moderate','cross','new','newGenus','rare','sameEnd'):
        if key=='new':u=np.array([r['family']not in prev[0]for r in rows])
        elif key=='newGenus':u=np.array([(r['family'],r['genus'])not in prev[1]for r in rows])
        elif key=='rare':u=np.array([r['color'] not in ('white','yellow') for r in rows])
        elif key=='sameEnd':u=np.ones(len(rows),bool)
        else:u=np.array([r[key]=='True'for r in rows])
        both=u[i]&u[j]
        if key=='sameEnd':both=np.array([seq[a][1][-1]==seq[b][1][-1]for a,b in pairs])
        masks[key]=clean&both
        masks[key+'Weak']=masks[key]&masks['weak']
        if key in ('strong','moderate','cross'):masks[key+'Same']=masks[key]&same;masks[key+'Different']=masks[key]&~same
    return pairs,masks,margin
def prev27():
    x=members25()+[r for r in ref15()if r['screen']]
    return {v['family'] for v in x},{(v['family'],v['genus'])for v in x}
def count27(rows,pairs):
    m=dict(a=rows);g=groups20(m,pairs)if len(pairs)else []
    return dict(pairs=len(pairs),species=len(set(pairs.ravel())),genera=len(g),families=len({k[0]for k,_ in g}))
def seqs27(rows):
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    return [[tuple(tok.encode(r[k],add_special_tokens=False).ids)for k in ('taxon','alias')]for r in rows]
