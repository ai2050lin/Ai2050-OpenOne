"""Local protocol preparation only. No model, observed tensors, server or runs."""
from pathlib import Path
from p4429_prepare import HERE, read, save, file_sha, digest, validate_plan, runtime_identity, check_write
import p4445_capture as cap

OLD=HERE/'result/p4440'
OUT=HERE/'result/p4445'
SCRIPT=HERE/'p4445_capture.py'
SPEC={'phrase':('crossed','9a86ad24eba72ef0d1397546f8e211379d14b8ac73efbae6d557ec11d962397a'),
      'route':('path','f6a1f14f20609db4862c6bf0466a1da295f39ebcd2f6ff79997ea19da77371bf')}

def build(name):
    stage,old=SPEC[name]
    src,code,qhash=cap.SOURCES[stage]
    plan_path=OLD/(name+'.plan.json')
    questions=OLD/(name+'.questions.json')
    cap.require(file_sha(plan_path)==old and file_sha(questions)==qhash and file_sha(HERE/src)==code,
                'changed P4440 version')
    p=read(plan_path)
    validate_plan(p)
    a=p['acquisition']
    cfg=p['analysis']['selection']
    ds=p['dataset']
    q=read(questions)
    ids,arms,batch=cap.identity(stage,cfg,q['cases'])
    cap.require(q['design']==cfg and stage==cfg['stage'] and len(ids)==ds['case_count'] and
                ds['questions_file_sha256']==p['questions_file_sha256']==a['questions_file_sha256']==qhash and
                code==p['entrypoint_sha256']==a['entrypoint_sha256'] and a['seed']==4440 and
                a['generation']['script_args']==p['execution_args']==[] and
                a['environment_sha256']==digest(runtime_identity()),'parent inputs or environment changed')
    entry=file_sha(SCRIPT)
    a['capture']['p4445']=dict(
        parent_code=code,parent_script=src,parent_plan=old,requires_run=cap.PARENT,
        requires_manifest=cap.PARENT_MANIFEST,builder_sha256=file_sha(Path(__file__)),
        gate='post SiLU',up='up projection',product='down projection input',
        post='post-attention residual',input='post-attention normalized MLP input',
        write='down projection output',output='post-MLP residual',
        B34=cfg['units'],B39='all 17408',residual_width=cap.HIDDEN,raw_bytes=cap.raw_bytes(len(ids),len(arms)),
        position='last valid token',layout='arm,case,coordinate. uint16 BF16 bits',arms=arms,batch=batch,
        case_id_sha256=digest(ids),technical=('Exact BF16 gate*up and post+write. '
            +('Match P4440 parent implementation on B34 product and B39 output in this run.'
              if stage=='crossed' else 'Require equal sham/repeat bits for all recorded fields.')))
    a['capture']['boundary']+=' Save B34/B39 gate fields at the answer cue in the same forwards. Archive native fields.'
    a['code_sha256']=digest([a['code_sha256'],code,entry,file_sha(Path(__file__))])
    p['entrypoint_sha256']=a['entrypoint_sha256']=entry
    p['analysis']['code_sha256']=digest([code,entry])
    p['analysis']['method_version']+='-p4445-passive-v2'
    p['title']='P4445 同次采集门控量 · '+p['title']
    p['principle']+=' 旧方案与本版二选一。只增加观察量，评分和门槛不变。暴露样本不用于独立确认。'
    validate_plan(p)
    return p

def freeze(name,p):
    dest=OUT/(name+'.plan.json')
    if not dest.exists():
        save(dest,p)
    cap.require(read(dest)==p and file_sha(dest)==digest(p),'plan drift, need new revision')
    return dest

if __name__=='__main__':
    check_write(OUT,8*2**20)
    plans={name:build(name) for name in SPEC}
    for name,p in plans.items():
        dest=freeze(name,p)
        print(name,file_sha(dest),p['dataset']['case_count'],p['acquisition']['capture']['p4445']['raw_bytes'])
