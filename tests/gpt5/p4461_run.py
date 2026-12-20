"""P4461: final state causal sufficiency for implicit part colour. Same old identities, new interventions."""
import os,traceback
import p4460_run as r
from p4460_run import (np,Path,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
  f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,NINE,HERE,t,m,g,a)
ROOT=a.BASE/'p4461'
D=ROOT/'local'
PLAN=ROOT/'plan.json'
PF=ROOT/'preflight.json'
PRIOR='b368e8122b6fdc3ec11cf334545026a35a4ecdb3ea70bb6fac81bd948676cedd'
LAYERS=[20,23,27,30,33]
ARMS=['base']+[key+str(i) for i in LAYERS for key in ['P','N']]
RULE=('P4458 identity probes and P4460 B33 products do not identify causal location. Same exposed Qwen3-14B '
 '1600 prompts only. At hs20/23/27/30/33 change only the last hidden state before the corresponding '
 'block. Use P reciprocal part (all 80) or N reciprocal noun (adjacent within equal token length in '
 'original order, odd last held unchanged, no answer-dependent matching). Previous positions EXACTLY '
 'unchanged. Reverse comparisons recover prefix-only transfers by identical alignment. No weight changes. '
 'Replay the four natural positions through hs33, prefix at 33, B34 products, final 6 states and '
 'scores exactly. Collect final residuals, natural pre-o attention head values and pre-MLP residuals '
 'at B20..34, nine native products, logits. Test if the final position is sufficient by hs27, and '
 'separately hs33. Two endpoints: B34 z9998 and final M=max white minus max other candidate token. '
 'For each long frame and both factors separately require RMSE vs natural donor <=50% of native '
 'difference RMS, pooled orders, RMS>=.25 and >=25 independent paired blocks, also test the '
 'noun by part interaction: error of contrast across opposite parts for N, paired nouns for P, '
 'relative to actual double difference. Failure anywhere rejects joint sufficiency. Report 11 centred '
 'colour maxima, unique top-1 changes, position of transition, worst cases, joint pass at each boundary, '
 '95% resampling at pair level seed4461. Test B as is, short descriptive only. No tuning or inference '
 'of onset between boundaries. CUDA BF16 SDPA batch8 left pad64 no KV, seed4440. GPU free>=12GiB, '
 'RAM and commit>=9GiB, budget 2700s and 6GiB disk. No remote registration or upload.')

def maps(rows):
    need(len(rows)==1600,'size')
    p=np.arange(len(rows))^1
    n=np.arange(len(rows))
    base=FRAME['old0'][::4]
    lens=np.array([len(rows[i]['spans']['N']) for i in base])
    pairs=[]
    for length in sorted(set(lens)):
        sub=np.flatnonzero(lens==length)
        pairs.extend(zip(sub[::2],sub[1::2]))
    pairs=np.array(pairs,dtype=int)
    for frame,ix in FRAME.items():
        cell=ix.reshape(80,4)
        for i,j in pairs:
            n[cell[i]]=cell[j]
            n[cell[j]]=cell[i]
        for i in ix:
            ref=rows[i]
            need(ref['noun']==rows[base[np.where(ix==i)[0][0]//4]]['noun'],'order')
            for key,j in [('P',p[i]),('N',n[i])]:
                alt=rows[j]
                need(ref['order']==alt['order'] and ref['pos']==alt['pos'] and ref['spans']==alt['spans'],'alignment')
                diff=np.flatnonzero(np.array(ref['ids'])!=alt['ids'])
                need((len(diff)>0)==(i!=j) and set(diff)<=set(ref['spans'][key]),'input control')
                need((ref['noun']==alt['noun'])==(key=='P' or i==j) and
                     (ref['role']==alt['role'])==(key=='N'),'factor')
    need(len(pairs)==38 and np.array_equal(n[n],np.arange(len(rows))) and np.array_equal(n[p],p[n]),'maps')
    return dict(P=p.tolist(),N=n.tolist(),pairs=pairs.tolist())

def design():
    p,q=r.design()
    need(file_sha(r.ROOT/'verification.json')==PRIOR and
         file_sha(r.ROOT/'token_verification.json')=='f190a21442eaa085f1a6951c42022e811057d3711fb0535ac5a63d256fd54f22','prior')
    sel=maps(q['cases'])
    need(digest(q)==p['acquisition']['questions_file_sha256'] and
         q['cases']==a.rows()[:1600],'inputs')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__).resolve(),HERE/'p4461_cuda.py',HERE/'p4461_score.py',HERE/'p4440_order.py']:
        scripts[path.name]=file_sha(path)
    p.update(title='P4461 同词长物名与部位互换，区分前文与末位置的真实作用',
      objective='测量在各层末位是否已携带物名、部位与两者交互对自然颜色的因果效应。',
      hypothesis='hs27 末位足够重现两种来源对 9998 和白色优势的改变。另测 hs33。',
      principle='配对等长，前文固定只交换末位置，反向读取前文互换，分开报告名称与部位。',
      alternatives='最后一处可以解码却未被使用，较早层仍依赖前文，模板影响，分母过小。',criteria=RULE,
      analysis=dict(method_version='p4461-boundary-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
        selection=dict(parent=PRIOR,maps=digest(sel),scripts=scripts,arms=ARMS),
        required_artifact_roles=['case_results','native_field']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),
        capture=dict(layers=list(range(20,41)),readouts=['answer'],batch=8,pad=64,arms=ARMS,donors=digest(sel),
         targets=['B34/U'+str(x) for x in NINE],boundary='Reciprocal last hidden exchange; retain natural prefix.'))
    validate_plan(p)
    return p,q,sel

def verify_data():
    r.verify_data()
    for v in read(r.ROOT/'verification.json')['runs']:
        folder=r.ROOT/v['folder']
        need(file_sha(folder/'index.json')==v['index'],'P4460')
    need(read(r.D/'index.json')['files']==src.inventory(r.D),'P4460 forecast')

def main(args):
    import p4461_cuda as gpu
    import p4461_score as score
    check_write(ROOT,6*2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    verify_data()
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            os.environ['AI2050_TEST_WORK_DIR']=str(D)
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'questions.json',q)
                save(D/'selection.json',sel)
                gpu.run(q,sel)
                host.write(D,*score.score(q,sel),first=True)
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
    if args.action=='verify':host.write(D,*score.score(q,sel),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
