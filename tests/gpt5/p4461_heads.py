"""P4461 attention output interventions after fixing disjoint names for discovery and testing."""
import p4461_resume as u
import p4461_matched as j
import p4461_run as c
from p4461_run import (np,Path,src,read,save,need,file_sha,digest,check_write,host,parent,os,traceback,
  f64,color,margin,rms,validate_plan,runtime_identity,FRAME,HERE,cap,GpuLease,NINE)
ROOT=c.ROOT/'heads'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='0d808c2b231750726efcd6961e83237c666f61fde0ceab74908266a67ee421c0'
LAYERS=range(23,33)
ARMS=['base']+[k+v for k in 'PN' for v in ['one','top','other','rest','all']]
RULE=('P4461 exploratory follow-up. Prior causal scan suggests earlier P and later N. Test a sparse native '
 'attention pathway instead of hidden swaps. Select from 400 layer-head pairs B23..32 by RMS of raw '
 'pre-o_proj head output difference (128 dimensions) between paired contexts, no predicted answers or '
 'outcome labels. Discovery=pair indices 0,2,...34 of 38 only two old frames; test=other 20 pairs '
 '(40 names, four long frames, 640 rows), disjoint names, all previously exposed, NOT blind. '
 'For P or N, at final token clamp selected head outputs before O to stored natural donor values, '
 'allow downstream recomputation in all free heads. Top1, top8, other-factor top8, remaining 392, '
 'all 400. Count not dose matched. Replay natural head values in this window, 4-position natural '
 'states, z9998 and output scores. B34 product and 48 first logits. Require all-head donor error <=.5 '
 'vs natural full change for each long frame, then relative to all-head induced change, require top8 '
 'transfer and restoration by all-others (top8 free) errors <=.50 both, RMS>=.25 for z9998 and M in '
 'each frame; require >=10% improvement vs other-factor top8 in each to claim advantage. Report signed '
 'projection and name-pair clustered intervals, 2000 draws seed4461, worst errors, mix by order, '
 'top-token outcomes. A free head is not fixed to its original value, so residual is complementary '
 'clamp not a formal necessity claim. No weight change. CUDA BF16 SDPA seed4440 batch8 pad64 '
 'no KV, GPU free >=12GiB, RAM and commit>=9GiB. Disk 5GiB and 1800s. No registration or upload.')

def split(sel):
    pairs=np.array(sel['pairs'])
    disc=np.arange(0,36,2)
    train=pairs[disc]
    test=np.delete(pairs,disc,axis=0)
    need(test.shape==(20,2) and not set(test.ravel())&set(train.ravel()),'split')
    def idx(names,frames):
        return np.concatenate([FRAME[k].reshape(80,4)[names].ravel() for k in frames])
    tr=idx(train,['old0','old1'])
    ix=idx(test,['old0','old1','A','B'])
    lookup={int(i):n for n,i in enumerate(ix)}
    out=dict(train=tr.tolist(),test=ix.tolist())
    for k in 'PN':
        out[k]=[lookup[sel[k][i]] for i in ix]
    return out

def design():
    p,full,maps=j.design()
    need(file_sha(j.D/'index.json')==REF,'matched')
    sel=split(maps)
    q=dict(full,cases=[full['cases'][i] for i in sel['test']])
    need(len(q['cases'])==640 and len({v['noun'] for v in q['cases']})==40 and
        not {full['cases'][i]['noun'] for i in sel['train']}&{v['noun'] for v in q['cases']},'separation')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__),HERE/'p4461_head_cuda.py',HERE/'p4461_head_score.py']:
        scripts[path.name]=file_sha(path)
    p.update(title='P4461 分物名检验 400 个原生注意力头中前八个的部位与物名传递',
      objective='判定阶段差异能否缩小到原生注意力头的有限子集。',criteria=RULE,
      hypothesis='按早期两问法的自然变化选出的八头能复现全部头互换，另一组不能。',
      principle='物名严格分组，原生头移入，头外自由重算，分开贡献与旁路。',
      alternatives='幅度主导、共同头或后续重算补偿，非独立意义家族。',
      dataset=dict(p['dataset'],id='p4461-heads-640',case_count=640,content_sha256=digest(q),
         questions_file_sha256=digest(q),split_manifest_sha256=digest(sel)),
      analysis=dict(method_version='p4461-head-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
        selection=dict(parent=REF,maps=digest(sel),scripts=scripts,arms=ARMS),
        required_artifact_roles=['case_results','native_field']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),inputs_sha256=digest([v['ids'] for v in q['cases']]),
        questions_file_sha256=digest(q),capture=dict(layers=list(range(23,41)),readouts=['answer'],
        batch=8,pad=64,arms=ARMS,targets=['B34/U9998'],boundary='Native attention pre-O, last only.'))
    validate_plan(p)
    return p,q,sel,maps

def choose(sel,maps):
    tr=np.array(sel['train'])
    scores={k:[] for k in 'PN'}
    for i in LAYERS:
        with np.load(c.D/f'base_{i+1}.npz') as f:v=f['head']
        for k in 'PN':
            other=np.array(maps[k])[tr]
            diff=f64(v[tr])-f64(v[other])
            scores[k].extend(np.sqrt(np.mean(diff.reshape(len(tr),40,128)**2,axis=(0,2))).tolist())
    return dict(scores=scores,ranks={k:np.argsort(-np.array(v),kind='stable').tolist() for k,v in scores.items()})

def heads(selection,code,layer):
    k=code[0]
    op=code[1:]
    top=selection['ranks'][k][:8]
    if op=='one':use=top[:1]
    elif op=='top':use=top
    elif op=='other':use=selection['ranks']['N' if k=='P' else 'P'][:8]
    elif op=='rest':use=selection['ranks'][k][8:]
    elif op=='all':use=range(400)
    else:raise ValueError(code)
    return [i%40 for i in use if i//40+23==layer]

def main(args):
    import p4461_head_cuda as gpu
    import p4461_head_score as score
    check_write(ROOT,5*2**30)
    p,q,sel,maps=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    u.verify_data()
    need(src.inventory(u.D)==read(u.D/'index.json')['files'],'resume')
    selection=choose(sel,maps)
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            os.environ['AI2050_TEST_WORK_DIR']=str(D)
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'questions.json',q)
                save(D/'selection.json',selection)
                save(D/'split.json',sel)
                gpu.run(q,sel,selection)
                host.write(D,*score.score(q,sel,selection),first=True)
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
    if args.action=='verify':host.write(D,*score.score(q,sel,selection),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
