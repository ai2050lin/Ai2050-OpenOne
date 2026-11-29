"""Register transfer-only scoring, keeping all source word sets and object pairs fixed."""
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from neutral_lexicon_transfer_material import D, SOURCE, PREVIOUS, TARGET, ROOT, METHOD, TITLE, Client, checked_dir, read, save, file_sha
from unaided_colour_memory import validate_plan, digest

ENTRY=Path(__file__).resolve()
WHY='只更换在独立开放关联词请求背景上冻结的词表。沿用原21个不重叠物对、原阈值与同一首步词表，首次检验13个细色词的同物优势是否超过三套匹配非色词。'
DEPS=['neutral_lexicon_transfer_material.py','neutral_transfer_score.py','lexicon_specificity_material.py','lexicon_specificity_score.py']
RULE=dict(population='104 historical families, 53 training, 42 prespecified eligible from prior replication (21 disjoint pairs); 5 other original eligible without a partner and 4 with prior exclusion retained. Only complete original direct color/shape and third colour-question reference are used. Old failed long frame retained with actual answers. Comparisons matched on coarse noun category, absolute position and final token. Five same-human-basic-hue pairs: descriptive only. These are exposed historical items not fresh external replication.',
       words='Only the 13 target and three disjoint lists of 13 fixed in training-side open-word request 3266/transfer-lexicons.json. Match source is nominal open association, still an object task. All complete unspaced single-token lowercase words primary, common 9 complete single-token title-case subset descriptive only. Original 3265 7/14 gate retained. No substituting cyan, other spellings or arbitrary synonyms.',
       endpoint='In each lexicon compute vector of logP after colour minus logP after shape; reference is another wording asking colour. Center within row, standardize each coordinate with 53 discovery families (population SD, separate fit for delta & reference), center again and unit normalize. Gain per family = dot(request,own ref) - dot(request,peer ref). Pair-average its two gains. Preserve per-word product decomposition for interpretation, original raw log probabilities, free outputs, EOS and token positions.',
       gate='Unchanged 3265 lower primary. For 21 disjoint pairs compare fine own advantage versus zero and separately fine minus each of 3 ordinary sets. Each mean >=.05 cosine, paired bootstrap (30000, seed 3265) concurrent two-sided familywise 95% Bonferroni CI lower>0 and one-sided exact sign p <=.0125, ties abs<=1e-10 ignored. Need all 4. At least 12 pairs, 3 strata, original material/behavior qualifications. Title descriptive only. No selection, neural intervention, additional inference or unique parameter-memory claim.',
       accounting='Per pair and word, note object/competing candidates, category/position, external basic hue, polysemy, identical vs changed natural answers, effect signs. Human typical colour, the reference task, next-token scores and native free answers remain distinct. CPU, 1 GiB disk allowance, no new model forward.')


def freeze(token):
    if (D/'registration.json').is_file():
        print(read(D/'registration.json')['id']);return
    checked_dir(D,1024**3,operation=TITLE)
    pr=read(D/'material-preview.json');spec=read(SOURCE/'transfer-lexicons.json');hist=read(D/'history.json')
    assert not pr['held_scores_scored'] and pr['verified_appends']==32448 and pr['families']==42 and len(pr['eligible_title'])==9
    assert pr['lexicon_sha']==file_sha(SOURCE/'transfer-lexicons.json') and pr['pairs_sha']==file_sha(PREVIOUS/'population.json')
    c=Client(token_file=token);exact=c.request('/runs?'+urlencode(dict(method=METHOD,limit=100)))
    assert exact['total']==0
    parent=hist['parents'][TARGET.name]['run'];ver={}
    for folder in (SOURCE,PREVIOUS,TARGET):
        h=hist['parents'][folder.name];r=c.request('/runs/'+h['run']+'/receipt?verify=true')
        assert r['readback_verified'] and not r['missing_core_roles'] and r['receipt_sha256']==h['receipt']
        vh={a['name']:a['sha256'] for a in r['artifacts']};files=set(h['files'])
        if folder==PREVIOUS:files.update(['case_results.jsonl','wordnet-license.txt'])
        assert all(vh[n]==file_sha(folder/n) for n in files)
        ver[folder.name]=dict(run=h['run'],receipt=r['receipt_sha256'],files={n:vh[n] for n in sorted(files)})
    save(D/'source-verify.json',dict(exact=exact,parents=ver))
    shutil.copyfile(SOURCE/'transfer-lexicons.json',D/'lexicons.json');shutil.copyfile(TARGET/'questions.jsonl',D/'questions.jsonl')
    shutil.copyfile(PREVIOUS/'wordnet-license.txt',D/'wordnet-license.txt')
    save(D/'seal.json',dict(lexicons=pr['lexicon_sha'],population=pr['pairs_sha'],title=pr['eligible_title'],history=file_sha(D/'history.json'),
                            preview=file_sha(D/'material-preview.json'),verified=file_sha(D/'source-verify.json')))
    code=file_sha(ENTRY);deps={n:file_sha(ENTRY.with_name(n)) for n in DEPS}
    orig=read(TARGET/'protocol.json');plan=orig|dict(title=TITLE,objective=WHY,hypothesis='用关联词请求背景公平匹配后，细色词的物名配对增益仍高于冻结的三套非色词。',principle=RULE['endpoint'],
          alternatives='一般词义联想、基本色或语义大类、参照也是问色及不同词义。',criteria=RULE['gate'],entrypoint_sha256=code,execution_args=['run'],
          analysis=dict(method_version=METHOD,selection=dict(rules=RULE,dependencies=deps,seal=file_sha(D/'seal.json')),code_sha256=digest([code,deps]),
                        scoring_sha256=deps['neutral_transfer_score.py'],required_artifact_roles=['case_results','questions','results','native_field']))
    validate_plan(plan);save(D/'protocol.json',plan);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert any(v['run_id']==parent and 'same_acquisition_key' in v['reasons'] for v in pf['matches']) and not any('same_analysis_key' in v['reasons'] for v in pf['matches'])
    reg=c.start(pf,'neutral-transfer-'+digest(plan)[:18],'analysis_only',WHY,parent);save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py')
    print(reg['id'],flush=True)


def run():
    from neutral_transfer_score import collect
    p=read(D/'protocol.json');s=p['analysis']['selection'];assert read(D/'registration.json')['state']=='running'
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and digest(p)==read(D/'preflight.json')['plan_sha256'] and file_sha(D/'seal.json')==s['seal']
    assert all(file_sha(ENTRY.with_name(n))==h for n,h in s['dependencies'].items())
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Starting frozen CPU evaluation of 312 archived vocabularies.',flush=True);collect()


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':run()
