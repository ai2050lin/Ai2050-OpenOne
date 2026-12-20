"""P4524. Offline, native Qwen3 flower prompts only, never change weights."""
from p4523_audit import *
import p4516_roster as roster16mod
import re, json, csv, itertools, os
R24=ROOT21.parent/'p4524'
N24=R24/'roster';G24=R24/'capture';D24=G24/'local';I24=R24/'identity'
E24=R24/'extension';S24=R24/'spill';J24=R24/'joint'
H23='822cfd4f75b2945e0f186bfae81e8248d731387bba95f8578cc7903cffb9939b'
SPEC24=dict(exposure='Prior P4523 materials open. CPU analysis on existing results plus only unseen texts for name controls if sufficient, no intervention or editing. Scientific + common names of plants, English flower only. No center calls.',
 question='Can identity and color generalize past terminal tokens, name spelling and family composition? Contrast name12 and answer34 plus their fixed product on the 64, assess held names in a 2055 gallery. Quantify collisions for all 64 and 5 prior cases. Reuse P4523 selectors only. No new threshold.',
 retrieval='Two names per gallery species, 2 old NP templates. Score candidates by mean over templates of centered normalized cosine separately per name, then max over the two names. Center at the corresponding legacy template name or query states averaged over the 163 training species only. Primary name12, controls hs0 name, hs34 answer, exact terminal token, cosine of binary character 2/3grams and of token sets. Remove source rendering for crossed old-name tests. Report within-genus rivals. No model answer, label, species, query index or resolved owner as retrieval feature. No fit on new outputs.',
 decision='New names: unique top1 in both shifted-order and name-first frames, versus spelling and tokens on identical targets. For identity require >.05 gain over both with paired 95% whole-family lower bounds above zero in the no-shared-token subset and the families outside 616+64. Compare to wrong congener. Counts under 20 genera/10 families descriptive. Accuracy of flower answers and scope separate. No causal claim. Stop edits if weak.',
 power='4000 family resamples, independent species as rows, one new name per species. Under worst case one independent observation per family, a two-sided 5%, 80% detectable paired difference is approximately 2.802/sqrt(F) with SD=1, report scarcity. Old ablations exploratory. Stage ceiling CPU 900s, 1GiB disk, GPU one Qwen3 BF16 job <=1800s serial, total project growth <5GiB, keep 20GiB.')

@lru_cache(None)
def prior24():
    check_write(R24,5*2**30)
    q=verify_parent23()
    a=read(ROOT23/'audit.json')
    need(file_sha(ROOT23/'audit.json')==H23 and all(file_sha(HERE/k)==v for k,v in a['code'].items()),'parent23')
    need(all(index23(ROOT23/k)==v for k,v in a['stages'].items()),'stage23')
    for root in [DG,OD,RD,D16,D21]:files15(root,['hs0.npy','hs12.npy','hs34.npy','questions.json','scores.npy'])
    need([file_sha(x) for x in roster16mod.raws]==roster16mod.hashes,'raw identity')
    return q

def plan24(q,fn,spec,deps=(),code=()):
    return dict(phase=4524,snapshot=q['snapshot'],design=q['design'],spec=SPEC24,detail=spec,parent=H23,receipt=None,scope=MODE15,
        runner=[platform.python_version(),np.__version__,scipy.__version__],inputs={k.name:check24(k)for k in deps},
        code={f:file_sha(HERE/f) for f in ['p4524_base.py',Path(fn).name,*code]})

def check24(root):
    plan=read(root/'offline_plan.json');d=root/'local';v=read(d/'index.json')
    need(v['state']=='completed' and v['plan']==file_sha(root/'offline_plan.json')==digest(plan)and plan['parent']==H23,'link '+root.name)
    need(all(file_sha(HERE/k)==x for k,x in plan['code'].items()),'code '+root.name)
    need(src.inventory(d)==v['files'],'inventory '+root.name)
    return file_sha(d/'index.json')

def stage24(root,calc,spec,deps=(),code=()):
    need(sys.argv[1:]in [['local'],['verify']],'action')
    first=sys.argv[1]=='local';print(parent.now(),root.name,'validate',flush=True)
    q=prior24()
    plan=plan24(q,calc.__code__.co_filename,spec,deps,code)
    d,ix=begin16(root,plan,first)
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
    print(parent.now(),root.name,first,len(rows),len(summary),check24(root),flush=True)

def seq24(v):
    return tuple(v['ids'][k]for k in v['spans']['N'])
def grams24(w):
    s='.'+w.lower()+'.'
    return {s[k:k+n]for n in (2,3)for k in range(len(s)+1-n)}
def binary24(x,y):
    vals={};r=[];c=[]
    for i,items in enumerate(x+y):
        for k in set(items):r.append(i);c.append(vals.setdefault(k,len(vals)))
    Z=csr_matrix((np.ones(len(r)),(r,c)))
    Z=Z.multiply(1/np.sqrt(Z.multiply(Z).sum(1))).tocsr()
    return (Z[:len(x)]@Z[len(x):].T).toarray()

def old_pos24(qs,l,pos):
    return B17(po.load15(qs,l).reshape(-1,2,2,4,5120)[:,:,:,pos]).astype(float)

def prefix24(q):
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,panel=data23(q)
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    need(len({v['code'] for v in items})==2055,'roster')
    need(all(seq24(qs[i])==seq24(qs[i+2])==tuple(tok.encode(qs[i]['noun'],add_special_tokens=False).ids) for j in range(2055) for i in [4*j,4*j+1]),'tokens')
    return items,qs,rows,ids,z,m,f,tr,te,lookup,extra,tok
