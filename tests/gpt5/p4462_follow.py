"""P4462 exploratory follow-up. One B34 scalar changes, clamp only selected downstream writes."""
import os,traceback
import p4462_resume as u
import p4462_path as w
from p4462_path import (np,Path,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
  f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,NINE,HERE,a,WHITE,c,e,START)
ROOT=e.ROOT.parent/'follow'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='71fd58950bc1e24b1315d7ad154bfe6cc0918a03e0a63e2f3ea23f4b2c664a85'
BLOCKS=list(range(35,40))
TESTS=dict(free=([],[]),att=(BLOCKS,[]),mlp=([],BLOCKS),both=(BLOCKS,BLOCKS),
    a36=([36],[]),m36=([],[36]),b36=([36],[36]),m37=([],[37]),m38=([],[38]),m39=([],[39]))
ARMS=['base']+[k+'_'+key for k in ['unit','control'] for key in TESTS
    if k=='unit' or key in ('free','att','mlp','both','m36','a36')]
RULE=('Exploratory post-selection: B36 chosen after the largest fall in pooled white losses upon '
 'allowing computation up to B36. Reuse P4462 1840 directions and preserved hs35 (recipient only '
 'or one B34 unit exchanged: 9998, secondary comparator 15391). Under each exchange, block '
 'changes of the last attention output, MLP output or both by replacing these writes with recipient '
 'natural values. In single block arms leave every other block completely free. Compare both paths '
 'over B35..39 and B36 alone. For 9998 also block MLP at B37, B38, B39 singly. '
 'Check exact same base and free states and scores, both blocked versus saved direct 9998. '
 'Primary 8 retained cells (fixed/random by four forms, min 15 pairs, 12 names). '
 'If delta=intervened M minus natural, D=delta(both), F=delta(free), use dot(delta(blocked)-F,'
 'D-F)/||D-F||^2 as conditional reversal of downstream reaction, not an additive mediation share. '
 'Require nontrivial RMS(D-F)>=.25. For all 8 cells hypothesize blocking MLP changes reverses >=.75 '
 'and blocking attention changes has absolute reversal <=.25. Separately require B36 MLP alone '
 '>=.20, absolute B36 attention <=.10 and more losses pooled for m36 vs free. '
 'Compare other layers, report signed changes, loss/recovery, net amplitude, same pairs all. '
 'No claims about unique mediation, control dose, labels or new families. Only paired comparisons. '
 'No weight edit. CUDA Qwen3-14B BF16 SDPA native pad64 batch8, output full64. Seed4440. '
 'Free GPU>=12GiB, RAM>=9GiB, disk 3GiB, budget 2700s. No registration or upload.')

def design():
    p,q,sel=u.design()
    need(file_sha(ROOT.parent/'verification.json')==REF,'receipt')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__),HERE/'p4462_follow_cuda.py',HERE/'p4462_follow_score.py']:
        scripts[path.name]=file_sha(path)
    p.update(title='P4462 在 9998 自然互换后单独阻断 B36 注意力或 MLP 的变化',
        objective='定位使单元调分变小的后续写入，并复查首词损伤。',
        hypothesis='后五层的衰减主要依赖 MLP 响应，B36 单层 MLP 有可识别的贡献。',
        principle='锁定接收者自然分支的局部写入，其余计算自由继续。',
        alternatives='注意力改写、不同层替代、舍入和小剂量主导。',criteria=RULE)
    p['analysis'].update(method_version='p4462-selective-block-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE))
    p['analysis']['selection'].update(scripts=scripts,prior=REF,arms=ARMS)
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        capture=dict(layers=list(range(33,41)),readouts=['answer'],batch=8,pad=64,arms=ARMS,
          lock={k:list(v) for k,v in TESTS.items()},targets=['B34/U9998','B34/U15391'],
          boundary='Lock only chosen writes after B34 unit swap, rest free.'))
    validate_plan(p)
    return p,q,sel

def verify_data():
    u.verify_data()
    need(src.inventory(u.D)==read(u.D/'index.json')['files'] and
        file_sha(u.D/'index.json')==read(ROOT.parent/'verification.json')['runs'][-1]['index'],'fields')
    host.reviewed(read(u.PLAN),u.ROOT,read(u.PF)['preflight_id'])

def main(args):
    import p4462_follow_cuda as gpu
    import p4462_follow_score as effect
    check_write(ROOT,3*2**30)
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
                gpu.run(q,sel)
                host.write(D,*effect.score(q,sel),first=True)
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
    if args.action=='verify':host.write(D,*effect.score(q,sel),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
