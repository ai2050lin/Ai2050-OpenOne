"""Register and archive a source audit of the sole two-name candidate on its existing pair."""
from pathlib import Path
import shutil
import sys
import free_fruit_unmeasured_partners as previous
from green_source_shape_technical import CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,save,validate_plan,write_questions
from white_source_shape_field_preflight import lines


OUT=previous.HERE/'result/entangled_hawthorn_orange_source_v1'
RUN='entangled-hawthorn-orange-source-v1'
METHOD='entangled-hawthorn-orange-source.v1'
RULE=('Adjudicate exactly the sole prior two-name match: Crataegus intricata versus Chaenomeles speciosa, target orange. '
      'Check exact species, fruit body and stage in the directory and in institutionally attributable independent botanical '
      'flora/herbarium or curated natural-history sources. Distinguish orange, orange-red, reddish brown, transitional orange '
      'and generic red; leaves, anthers, flowers and names cannot supply fruit hue. Separate positive documentation of orange '
      'from absence of orange in a nonexhaustive source. Require an independent explicit mature fruit-body orange witness '
      'before designating the hawthorn as a verified orange comparator. Conflicting ranges or stage uncertainty stay visible. '
      'Keep actual URLs, titles, short source-specific anchors, author/source dependence, errors and missing evidence. '
      'Never count this one-old-one-unmeasured pair toward twelve entirely new physical pairs. No model run.')


def main(action):
    checked_dir(OUT,32*2**20,operation='文献核对唯一四格橙色候选')
    cli,c=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(c)
    old=previous.catalogue.verify(cli,previous.OUT,previous.RUN,['protocol.json','case_results.jsonl','conclusion.json'])
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not cli.request('/runs?method='+METHOD+'&limit=1')['total']
        q,=[r for r in lines(previous.OUT/'case_results.jsonl') if r['selected'] and r['view']=='both']
        assert q['candidate']['taxon']=='Crataegus intricata' and q['anchor']=='Chaenomeles'
        write_questions(OUT/'questions.jsonl',[q])
        plan=read(previous.OUT/'protocol.json')
        s=dict(rule=RULE,parent=old,pair=file_sha(OUT/'questions.jsonl'))
        plan.update(title='候选山楂的橙色是否指成熟果体',objective=RULE,criteria=RULE,
                    principle='Contrast species-level linked descriptions and evidence of developmental stage before assigning a mature colour.',
                    hypothesis='The prior directory orange category denotes the ripe fruit body in an independent source.',
                    alternatives='Transitional colour, range variation, neighbouring species, or a non-fruit organ.',
                    analysis=dict(method_version=METHOD,selection=s,scoring_sha256=digest(s),code_sha256=file_sha(Path(__file__)),
                                  required_artifact_roles=['questions','case_results','protocol','results','log','script','reproducibility']))
        validate_plan(plan);pf=cli.preflight(plan)
        assert any(r['run_id']==previous.RUN and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','针对已有唯一双名称配对，独立核验橙色出处及成熟阶段。',previous.RUN))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    if action=='freeze':return
    assert action=='archive'
    if (OUT/'server-receipt.json').exists():return readback(c,OUT,RUN,read(OUT/'server-receipt.json'))
    findings=read(OUT/'sources.json')
    assert findings['studied_pair']==['Chaenomeles speciosa','Crataegus intricata']
    assert all(r['url'].startswith('https://') and r['taxon'] in findings['studied_pair'] for r in findings['observations'])
    write_questions(OUT/'case_results.jsonl',findings['observations']);save(OUT/'conclusion.json',findings['conclusion'])
    (OUT/'runtime.log').write_text('Source-only adjudication of the unique archived pair; no model inference or independent behavioural replication.\n',encoding='utf8')
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','sources.json':'reproducibility','protocol.json':'protocol','runtime.log':'log',
           'centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility'}
    p=Path(__file__);shutil.copyfile(p,OUT/p.name);files[p.name]='script'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt=cli.submit(RUN,OUT/'archive-files.json','completed','橙色果体成熟阶段、来源资格与未测行为分别登记。');readback(c,OUT,RUN,receipt)
    print('Verified',len(receipt['artifacts']),flush=True)


if __name__=='__main__':main(sys.argv[1])
