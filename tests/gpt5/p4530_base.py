"""P4530. Offline follow-up of the two-score domination witnesses, not an edit."""
import p4524_base
from p4529_audit import *
R30=R29.parent/'p4530';M30=R30/'cases';C30=R30/'native';D30=C30/'local'
A30=R30/'account';F30=R30/'forecast';U30=R30/'units';X30=R30/'extra'
HASH30='da46716484e5106b01e0526a65f1ec34d345affa842b1f5b698d1887365adca3'
SPEC30=dict(
    scope='Qwen3-14B local BF16 frozen P4529 flower queries, forms NP2 and PN4, no color hints. Old exposed 164 selectors, 242 historical labels and 1612 outside. No center, no edit, no steering. Keep fit and historic names separate, no opening reserved families. 4 GiB new storage budget plus reserve, CPU 1200s per stage, one streamed CUDA job <1800s capped.',
    hypothesis='Are residual writes near the answer selecting identity, amplifying a rival, or only changing vector norm? Use the exact 112 all and 69 same-genus same-color reversals plus all available non-reversal controls. Largest minimum coordinate excess in P4529 two-score space, real names only. Other nonwinning alternatives retained in full-catalog tests. Post-selection, no significance on discovery.',
    capture='Read all old state boundaries. For a fixed witness union only, recover previously absent attention heads, mid and MLP products of blocks 27..33 at the final position. Reuse P4517 exact rows. One extra anchor batch. Must replay all 4 recorded positions through hs34 exactly in batches of 8 right padded to 64. No extrapolation to behavioral change. Project head and down columns onto old answer34 weights in FP32, no TF32. Fully local. Save only missing module outputs and projections.',
    analysis='h27..34 only, block l consumes h[l]. For fixed signed readout and each normalized state, split change as average inverse norm times projected raw write plus average projected raw state times change of inverse norm. Apply separately to physical attention and MLP additions, record numerical residual between down/O products and actual write. Verify telescoping to 1e-8 and raw accounting mean absolute residual <=.01 before interpreting native units. Compare all target vs rival directions and backward reference. No causal semantics.',
    prediction='Use complete roster and all aliases as in P4529, fixed x and direct projection of h27..h33 into y. Compare timing of domination alarms against endpoint. Do not use terminal winning competitors as forecast inputs. Count all switches and early false positives on same population. For promotion require recall and precision >=.90 and >=20 affected genera and 10 families for both full and congeneric same-color sets. Already exposed, diagnostic only.',
    branch='Third readout from unit raw end-state h34-h27 (normalize raw difference). P4523 exact QR address, same 164x4 plus 155x4 constraints. Controls h27, h33, fixed earlier equal span h27-h20. Compare at same budget. Require no loss of any of the old 3 passes, >=20 genera 10 families strong same and different simultaneous targets with stable answers. No choice of thresholds per target. Report necessary upper bounds separately. No actual edit.')
@lru_cache(None)
def prior30():
    check_write(R30,4*2**30);q=prior29()
    a=read(R29/'audit.json')
    need(file_sha(R29/'audit.json')==HASH30 and all(file_sha(HERE/k)==h for k,h in a['code'].items())and
         all(check29(R29/k)==h for k,h in a['stages'].items()),'prior')
    return q
def check30(root):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(p['parent']==HASH30 and ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p),'plan')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items()) and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan30(q,fn,spec,deps=(),files=()):
    return dict(phase=4530,scope=MODE15,receipt=None,parent=HASH30,design=q['design'],snapshot=q['snapshot'],
        runner=[platform.python_version(),np.__version__,scipy.__version__],spec=SPEC30,detail=spec,
        inputs={k.name:check30(k)for k in deps},code={s:file_sha(HERE/s)for s in ['p4530_base.py',Path(fn).name,'p4529_audit.py','p4529_bounds.py','p4529_selectors.py','p4526_repanel.py',*files]})
def stage30(root,calc,spec,deps=(),files=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior30();p=plan30(q,calc.__code__.co_filename,spec,deps,files)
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
    print(parent.now(),root.name,first,len(cases),len(rows),check30(root),flush=True)
def source30():
    r,m=samples29();a=layout16();bank=meta28();o=panel28(S29)['outside'];te=panel28(P26)['test']
    # Physical file and local row ids, exactly P4529 order.
    origin=m['origin'][:,1].reshape(-1,2).tolist()
    for j in o:
        if j<1323:
            v,j0=(4,j)if j<895 else (5,te[j-895])
            origin.extend([[v,int(j0*4+k)]for k in range(4)])
        else:
            origin.extend([a['idx'][a['ids'][bank[j][key],h]].tolist()for key in ['taxon','alias']for h in (2,4)])
    return np.array(origin),r,[bank[j]for j in o]
DIR30=[DG,OD,RD,D16,D27,D25]
def fetch30(src,l,position=None):
    buf=np.empty((len(src),4,5120)if position is None else (len(src),5120),dtype=np.uint16)
    for k,d in enumerate(DIR30):
        u,v=np.where(src[:,0]==k)[0],src[src[:,0]==k,1]
        if not len(u):continue
        H=np.load(d/f'hs{l}.npy',mmap_mode='r')
        buf[u]=H[v]if position is None else H[v,position]
    return buf
def masks30(P):
    return dict(all=np.ones(len(P['selector']),bool)&~P['near'],near=P['near'])
