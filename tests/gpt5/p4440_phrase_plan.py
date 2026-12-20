"""Freeze the two missing order-by-wording diagnostic cells without making predictions."""
from p4440_prepare_path import parent,D,HERE
from p4429_prepare import save,read,file_sha,digest
from deploy.test_archive_client import validate_plan, runtime_identity
from pathlib import Path
def freeze():
    q,_,plan,ref=parent()
    new=read(D/'crossed-inputs.json')
    assert new['source']==ref
    cfg=q['design'];cfg.update(criteria=new['criteria'],stage='crossed',docs=dict(parent=ref))
    q['cases']=rows=new['cases']
    assert len(rows)==168
    out=D/'phrase.questions.json'
    if out.exists():assert q==read(out)
    else:save(out,q)
    code=file_sha(HERE/'p4440_phrase.py')
    tags=dict(entrypoint_sha256=code,questions_file_sha256=file_sha(out))
    title='P4440 内外部位措辞与提问句框交叉补格'
    plan.update(title=title,objective=title,principle='保持题面框架不变换部位说法，并反向补全。旧两格不重采。',
        hypothesis='第二种问法的双问失败随句框而非仅随部位措辞改变。',alternatives='问法和部位交互、首词格式或词形。',
        family_ids=['food-part-crossed-v1'],criteria=cfg['criteria'],**tags)
    plan['dataset'].update(id='food-part-crossed',revision='v1',content_sha256=digest(q),case_count=len(rows),
        split_manifest_sha256=digest([[r['case_id'],r['stage'],r['genus']] for r in rows]),
        exposure='Exploratory after outcome exposure in two original diagonal conditions.',questions_file_sha256=file_sha(out))
    plan['acquisition'].update(code_sha256=digest([code,file_sha(Path(__file__)),file_sha(HERE/'p4440_prepare_path.py'),file_sha(HERE/'p4440_design.py')]),
        inputs_sha256=digest([r['ids'] for r in rows]),environment_sha256=digest(runtime_identity()),**tags)
    plan['analysis'].update(selection=cfg,method_version='p4440-crossed-v1',code_sha256=code,scoring_sha256=digest(cfg['criteria']))
    validate_plan(plan)
    dest=D/'phrase.plan.json'
    if dest.exists():assert read(dest)['analysis']==plan['analysis']
    else:save(dest,plan)
    print('Validated diagnostic plan only',len(rows))
if __name__=='__main__':freeze()
