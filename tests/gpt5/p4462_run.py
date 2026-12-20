"""P4462. Competition for white-colour answers in previously exposed Qwen3-14B natural states."""
import os,time,traceback
import p4461_run as c
import p4461_natural as n
import p4461_verify as v
import p4456_metrics as original
from p4461_run import (np,Path,r,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
  f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,NINE,HERE,t,m,g,a)
ROOT=a.BASE/'p4462'/'competition'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
PRIOR='0f081203d0e11063234679e0e0c4bb9740c34d12f96b4f110057279b12e8b888'
TRAIN=n.TRAIN
WHITE=9
RULE=('P4461 exposed data. Did matching on near-equal margins exaggerate the forecast failure? '
 'Rebuild P4456 caliper and P4457 57 pairs, test also all pairs of old always-white same-role '
 'endpoints with no margin matching, unmatched remainder, those remaining white in each frame, '
 'all pairs of current always-white across orders, 38 noun pairs selected by token length as unconditional '
 'control. In addition report old matched vs unmatched on IDENTICAL endpoints across orders. '
 'M=max white token minus strongest of 10 other colour maxima. Report white and rival raw and centred '
 'components (subtract equal-colour mean of 11 maxima). For a pair the fixed rival is strongest on '
 'the midpoint of two 11-vectors; separate relative advantage above it and record nonunique rivals. '
 'Decompose natural score differences from hs34 through B34..39 via final RMS and final chosen token '
 'only for ledger, include BF16 discrepancy. Not a causal or prospective claim. '
 'Prospective-style readout per row: only hs34 final position, actual nine B34 gate/up rows, ignoring '
 'B34 attention, plus unembedding at hs34. Fit 11 centred maxima by ridge, concatenate the two feature '
 'blocks after pilot RMS standardization. Training only 24 separate names, 192 old questions. '
 'Compare earlier nine-to-M and residual-to-M, direct early lens, nine-only 11 logits, '
 'full residual ridge to 11, one 9998 and lexical. No other-part or fitted-item output, '
 'future scale, winner or partner as input. Later states explicitly diagnostic. '
 'Require primary combined paired RMSE <=.75 zero and <=.9 previous nine for every long frame '
 'on frozen57 AND all old stable, >=20 pairs and >=12 names each. Require <=.75 on currently still '
 'white subset also. Report max errors, sign, stable counts, by-order, winner accuracy and '
 'bootstrap ratios with shared noun multiplicities (2000 draws seed4462); no significance claim. '
 'Short descriptive. CPU 900s, free RAM 6GiB, disk 2GiB; no forward or remote registration.')

def design():
    p,q,rows=n.design()
    need(file_sha(ROOT.parent/'local'/'index.json')=='73c9a543b350ce06ec1e819aac781f8f88f95b63dca8aeeda2d4d5b13f86d6ae'
        and read(ROOT.parent/'plan.json')['criteria']==RULE,'keep failed preflight and criteria')
    need(file_sha(c.ROOT/'verification.json')==PRIOR,'parent')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__),Path(v.__file__),Path(original.__file__),HERE/'p4462_score.py']:
        scripts[path.name]=file_sha(path)
    p.update(title='P4462 同白分差和竞争色来源，旧匹配与完整同白组对比',
        objective='分开白色读出、竞争色、换色以及按分差筛选产生的影响。',
        hypothesis='单题 hs34 联合九项和早期色词读数可以预报近邻分差。',
        alternatives='同色分差被筛窄、末层补偿、非白色竞争或隐藏尺度漂移。',
        principle='同一批题按三种配对约束复核并分解原始分数，区分回看和早期预测。',criteria=RULE,
        analysis=dict(method_version='p4462-competition-v2',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(parent=PRIOR,source=digest(rows[:1792]),scripts=scripts,
              pairs=digest(a.frozen.read_pairs().tolist()),runtime=digest(runtime_identity())),
          required_artifact_roles=['case_results']))
    validate_plan(p)
    return p,q,rows[:1792]

def verify_data():
    v.u.verify_data()
    records=read(c.ROOT/'verification.json')['runs']
    for row in records:
        need(file_sha(c.ROOT/row['folder']/'index.json')==row['index'],'record')
    for module in [n,v.u]:
        need(src.inventory(module.D)==read(module.D/'index.json')['files'],'P4461 fields')
    need(src.inventory(r.CPU)==read(r.CPU/'index.json')['files'],'head')
    need(src.inventory(a.frozen.addr.b.D)==read(a.frozen.addr.b.D/'index.json')['files'],'P4456 pairs')

def source(q):
    x={}
    for k in ['raw','scores']:
        seq=[]
        for p in a.FOLDERS[:4]:
            with np.load(p/'base.npz') as f:seq.append(f[k].astype(float))
        x[k]=np.concatenate(seq)
    need(x['raw'].shape==(1792,48) and q['design']['colors'][WHITE]=='white','layout')
    x['labels']=color(x['scores'],q)
    with np.load(r.CPU/'basis.npz') as f:x['head']=f['head']/read(r.CPU/'selection.json')['scale']
    with np.load(r.D/'weights.npz') as f:
        x['wu'],x['wg']=f['wu'],f['wg']
    for idx,p in enumerate(a.FOLDERS[:4]):
        with np.load(p/'states_32.npz') as f:
            s=f['states'][2,:,-1]
            x.setdefault('state',[]).append(s)
        with np.load(p/'states_00.npz') as f:
            w=f['states'][0,:,:2].reshape(len(s),-1)
            x.setdefault('words',[]).append(w)
    for k in ('state','words'):x[k]=f64(np.concatenate(x[k]))
    need(x['state'].shape==(1792,5120),'state')
    return x

def tail():
    for l in range(6):
        data=[]
        for p in a.FOLDERS[:4]:
            with np.load(p/'base.npz') as f:data.append(f['states'][l])
        yield 35+l,f64(np.concatenate(data))

def maxima(raw,q):
    cuts=np.cumsum([len(x) for x in q['design']['choices']])
    blocks=np.split(raw,cuts[:-1],1)
    values=np.stack([v.max(1) for v in blocks],1)
    cols=np.stack([v.argmax(1)+offset for offset,v in zip([0,*cuts[:-1]],blocks,strict=True)],1)
    return values,cols

def center(y):return y-y.mean(1,keepdims=True)

def rival(y):
    x=y.copy()
    x[:,WHITE]=-np.inf
    return x.argmax(1)

def gap(y):return y[:,WHITE]-y[np.arange(len(y)),rival(y)]

def block(x):
    z=x-x[TRAIN].mean(0)
    return z/np.sqrt(np.mean(np.sum(z[TRAIN]**2,1)))

def forecast(q,x):
    # Only training labels. Evaluation outcomes are intentionally absent.
    y=center(maxima(x['raw'][TRAIN],q)[0])
    def fit(v,target=y):
        xx=block(v)
        gram=xx[TRAIN]@xx[TRAIN].T
        gram.flat[::len(TRAIN)+1]+=.01*np.mean(gram.diagonal())
        mean=target.mean(0)
        return mean+(xx@xx[TRAIN].T)@np.linalg.solve(gram,target-mean)
    v=n.norm(x['state'])
    nine=(v@x['wu'].T)*r.silu(v@x['wg'].T)
    early=center(maxima(v@x['head'].T,q)[0])
    both=np.column_stack([block(nine),block(early)])
    per=dict(combined=fit(both),nine11=fit(nine),lens=early,lens11=fit(early),full11=fit(v),lex=fit(x['words']))
    m0={k:gap(w) for k,w in per.items()}
    for name,feat in [('nine',nine),('full',v),('one',nine[:,[-1]]),('direct',both)]:
        m0[name]=fit(feat,gap(y)[:,None])[:,0]
    return m0,per

def endpoint(frame):
    return FRAME[frame].reshape(80,2,2).transpose(0,2,1).reshape(160,2)

def combinations(stable):
    i,j=np.triu_indices(160,1)
    valid=(i%2==j%2)&stable[i]&stable[j]
    return np.stack([i[valid],j[valid]],1)

def cohorts(q,rows,x):
    labels=x['labels']
    indices=original.matched(rows[:640],labels[:640],margin(x['raw'][:640],q),WHITE)
    need([list(p) for p in indices]==read(a.frozen.addr.b.D/'conclusion.json')['pair_ids'],'original matching')
    old=(labels[endpoint('old0')]==WHITE).all(1)&(labels[endpoint('old1')]==WHITE).all(1)
    chosen=sorted(set(tuple(sorted((int(a.T[i]),int(a.T[j])))) for i,j in indices if old[a.T[i]] and old[a.T[j]]))
    fixed=a.frozen.read_pairs()
    need(np.array_equal(chosen,fixed),'fixed')
    stable=combinations(old)
    used=np.zeros(160,bool)
    used[fixed.ravel()]=True
    same=combinations(used)
    rest=np.asarray([v for v in same if tuple(v) not in chosen])
    aligned=np.array(read(v_path()/'selection.json')['pairs'])
    aligned=np.concatenate([2*aligned,2*aligned+1])
    sets={}
    for key in FRAME:
        white=(labels[endpoint(key)]==WHITE).all(1)
        sets[key]=dict(fixed=fixed,stable=stable,remainder=rest,endpoints=same,current=combinations(white),
                       kept=fixed[white[fixed].all(1)],retained=stable[white[stable].all(1)],aligned=aligned)
    return sets

def v_path():return v.u.D

def main(args):
    import p4462_score as sc
    check_write(ROOT,2*2**30)
    p,q,rows=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    verify_data()
    need(min(parent.ram())>6*2**30,'RAM')
    if args.action=='local':
        D.mkdir()
        os.environ['AI2050_TEST_WORK_DIR']=str(D)
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            sc.compute(q,rows,True)
            need(design()[0]==p,'drift')
            idx['state']='completed'
        except BaseException:
            idx.update(error=traceback.format_exc())
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'artifacts')
    if args.action=='verify':sc.compute(q,rows,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
