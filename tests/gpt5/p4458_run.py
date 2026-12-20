"""P4458. Frozen, exposed data only. No GPU, training or remote registration."""
import json,traceback,time,csv
import p4457_ending as end
import p4457_transfer2 as new
import p4457_transfer2_score as frozen
import p4457_address as fit
import p4456_birds as bird
import p4456_run as host
from p4456_basis import (Path,BASE,prev,src,np,read,save,freeze,need,file_sha,digest,check_write,
                         cap,f64,color,validate_plan,runtime_identity,parent)
ROOT=BASE/'p4458'
D=ROOT/'local'
PF=ROOT/'preflight.json'
HERE=Path(__file__).resolve().parent
PROOF=BASE/'p4457'/'verification.json'
PARENTS=[prev.D,new.D,end.D,end.stop.D,bird.D,fit.D]
FOLDERS=[prev.D/'evaluation',new.D/'test',end.D,prev.D/'discovery',new.D/'pilot',end.OLD,bird.D/'test']
LABELS=['old','fresh','long','old_dev','fresh_dev','long_dev','bird']
SLICES=[slice(None)]*5+[np.flatnonzero(np.arange(192)//4%2==1),slice(None)]
PATHS=[p/'questions.json' for p in FOLDERS]
TARGET=frozen.identity()
ODD=np.flatnonzero(np.arange(640)//4%2==1)
TRAIN=[ODD-4,ODD]
INDICES=dict(A=640+TRAIN[0],B=1280+np.arange(320),S=640+TRAIN[1])
PILOT=dict(A=1792+TRAIN[0][:96],B=1984+np.arange(96),S=1792+TRAIN[1][:96])
T=np.concatenate([TARGET,TARGET,TARGET[ODD],np.full(736,-1)])
RULE=('All P4455-7 prompts exposed. Local diagnostic, no new model runs, no edits. Reuse 640 old '
      'food evaluations, 320 A long, 320 B long, 320 B short, 192 old pilots, 96 pilots per matched '
      'new cell and 256 bird guards. Exclude failed A-short. Reference set = frozen 57 old white pairs. '
      'First verify exact P4457 43 to 18, 0 and 0 B33 squared-selector decisions before any interpretation. '
      'All old forms independently fit role+name labels, exact REG 1e-6 mean diag raw ridge, same joint labels. '
      'At hs0..40, all four positions, report raw score argmax (tie counted as failure) by order and form. '
      'Name and part via sum of corresponding fitted outputs, joint via 160 scores. At first endpoint only '
      'evaluate NP name or PN part. Second field endpoint, newline and final can evaluate all three. '
      'Use minimum across both training forms for transfer, report all. Report first 3 consecutive layers '
      'of >=90% name, part or joint per cell pooled orders, also record per-order failures. '
      'Locate a reproducible divergence only when old held and new A scores >=.8 yet B long at least '
      '20 points below A for three consecutive layers. No causal inference from a probe. '
      'Separate discrimination from amplitude. Report P4457 squared leakage for old+cell and expanded '
      'guards (threshold .1) across layers, original linear as control. Focus matched A vs B long '
      'where both use The answer is. No use of order or label at inference. B33 and B34 product comparisons; '
      'B31..32 full products not recorded on old prompts, compare their raw residual states only. '
      'Detail target shrinkage, weakest targets, harms by same name opposite part, other names initially '
      'white vs other or noncolour, pilot foods vs birds. Attribute lost pairs via all crossing groups '
      'and leave-group-out; overlaps not additive. Pair and distinct name denominators separately. '
      'Decide between remaining name, role discrimination, joint binding or protection failure; no proof '
      'of intrinsic addresses or a unique layer. CPU cap 1200s, 1024MiB disk, 6GiB free RAM, no upload.')

def rows():
    groups=[]
    for path,sl in zip(PATHS,SLICES):
        q=read(path)
        items=q if isinstance(q,list) else q['cases']
        groups.append([items[i] for i in np.arange(len(items))[sl]])
    need([len(t) for t in groups]==[640,640,320,192,192,96,256],'group sizes')
    records=sum(groups,[])
    need(len(records)==len(set(r['case_id'] for r in records))==len(T)==2336,'coverage')
    for k,ix in INDICES.items():
        for j,z in enumerate(ix):
            r=records[z]
            need(all(records[int(a[j])][l]==r[l] for a in TRAIN for l in ['role','noun','order']),'match')
    for r in records:
        a,b,c,d=r['pos']
        need(a<b<c<d==len(r['ids'])-1 and a==r['spans'][r['order'][0]][-1] and
             b==r['spans'][r['order'][1]][-1] and b+1==c,'positions')
    return records

def identity():
    need(file_sha(PROOF)=='2fa0dda48883ac14d58965999372b8164cad1a9ce0e8125ab752bb045f3feb5a','P4457')
    expected={i['panel']:i['index'] for i in read(PROOF)['runs']}
    hashes=[file_sha(p/'index.json') for p in PARENTS]
    need(hashes==[fit.b.PARENT,expected['transfer2'],expected['ending'],expected['swap'],
         '509c9d7351594993202ad5ad6db862d9dbe08144a40e988c984ca8e929f16a0c',expected['address']],'parents')
    return hashes

def design():
    parents=identity()
    p=read(new.PLAN)
    scripts={f.name:file_sha(f) for f in [Path(__file__),HERE/'p4458_metrics.py']}
    inputs=rows()
    old=read(prev.PLAN)
    need(all(read(path.parent/'runtime.json')['snapshot']==read(new.D/'test/runtime.json')['snapshot'] for path in PATHS
             if (path.parent/'runtime.json').exists()),'runtime')
    need(old['acquisition']['model_snapshot']==p['acquisition']['model_snapshot'] and
         old['acquisition']['tokenizer_sha256']==p['acquisition']['tokenizer_sha256'],'snapshot')
    # Keep the acquisition identity of the main reused field, bind all other fields in the analysis.
    plan=dict(p,title='P4458 同色选择从何处失效及误伤源复核',criteria=RULE,
         objective='区分物名读出、部位、绑定、幅度和拟合外保护。',
         principle='旧原场全层三处可见位置及第一处单因子对照，按物名和原答白色核验最坏干扰。',
         hypothesis='在相同长尾句下，跨题干物名或部位绑定识别会持续下降。',
         alternatives='排名仍可读但保护失败，模板平移，负例不足，位置和数值精度。',
         analysis=dict(method_version='p4458-transfer-map-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
             selection=dict(parents=parents,source_count=2336,acquisitions=[file_sha(k) for k in PATHS],
                ids=digest([x['case_id'] for x in inputs]),tokens=digest([x['ids'] for x in inputs]),scripts=scripts,
                runtime=digest(runtime_identity())),required_artifact_roles=['case_results']))
    need(validate_plan(plan)[0]==validate_plan(p)[0],'no acquisition change')
    return plan

def verify_data():
    identity()
    for folder in PARENTS:
        for k,h in read(folder/'index.json')['files'].items():
            need(file_sha(folder/k)==h,'file '+k)
    need(not (end.stop.D/'test').exists(),'failed group excluded')

def field(folder,part,sl):
    with np.load(folder/part,allow_pickle=False) as f:
        return f['product'][0,sl] if part.startswith('natural') else f['states'][:,sl]

def raw(part):
    return np.concatenate([field(p,part,sl) for p,sl in zip(FOLDERS,SLICES)],axis=0 if part.startswith('natural') else 1)

def original_answers():
    q=read(new.D/'test/questions.json')
    ans=[]
    for path,sl in zip(FOLDERS,SLICES):
        with np.load(path/'base.npz') as f:
            ans.extend(color(f['scores'],q)[sl])
    labels=q['design']['colors']
    return np.asarray([labels[i] if i>=0 else 'unresolved' for i in ans])

def compute(folder,first):
    import p4458_metrics as m
    start=time.monotonic()
    def log(i,n):
        seconds=time.monotonic()-start
        line=f'{parent.now()} field {i}/{n} elapsed_s={seconds:.1f} ETA_s={seconds*(n-i)/max(1,i):.1f} free_GiB={min(parent.ram())/2**30:.1f}'
        print(line,flush=True)
        if first:
            with (folder/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)
        need(seconds<1200 and min(parent.ram())>2*2**30,'resource guard')
        check_write(folder,512*2**20)
    records=rows()
    pairs=frozen.read_pairs()
    labels=original_answers()
    log(0,43)
    table,details,losses,rep=m.analyze(raw,records,pairs,labels,log)
    host.write(folder,rep,table,[],first)
    src.write_csv(folder/'breakdown.csv',details)
    src.write_csv(folder/'pair_losses.csv',losses)

def main(args):
    check_write(ROOT,1024*2**20)
    p=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    verify_data()
    need(min(parent.ram())>6*2**30,'RAM')
    if args.action=='local':
        D.mkdir()
        idx=dict(state='failed',start=parent.now(),scope=RULE,run_id=None)
        try:
            compute(D,True)
            need(p==design(),'plan drift')
            idx['state']='completed'
        except BaseException:
            idx['error']=traceback.format_exc()
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and src.inventory(D)==idx['files'],'files')
    if args.action=='verify':compute(D,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
