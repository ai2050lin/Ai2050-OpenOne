"""Audit the archived factorial's human reference and bilingual answer semantics."""
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import json
import shutil
import sys

from unaided_colour_answer_audit import Client, checked_dir, digest, file_sha, lines, read, save, validate_plan, write_lines
from unaided_yellow_factorial import OUT as PREVIOUS, ROOT

PARENT = Path(read(PREVIOUS/'work.json')['work'])
OUT = PREVIOUS.parent/'unaided_yellow_calibration_v1'
ENTRY = Path(__file__).resolve()
METHOD = 'unaided-human-yellow-ratings-masked-answers.v1'
WHY = '复用 424 条无档案回答，核对黄色误报与同物名人类逐人颜色评分的关系，并遮蔽条件重读严格口径未计的自由回答。'
REV = '581608cfc4d9b485182c6f5f40dd2ab7540cec66'
BASE = 'https://raw.githubusercontent.com/nala-cub/coda/'+REV+'/'
FILES = {'ratings-source.jsonl':'projects/coda/data/coda/annotations.jsonl',
         'coda-method.txt':'projects/coda/probing/dataset/dataset.py','CoDa-LICENSE.txt':'LICENSE'}
INPUTS = ['case_results.jsonl','questions.jsonl','conclusion.json','native-answers.jsonl','native.json','view-check.json','物品原值-3D.html']
RULES = dict(
    sample='All 53 previously exposed discovery families and 8 answers each from 3201. 47 non-yellow modal references in the primary analysis. No new inference, no interventions. 3201 thresholds and outcomes remain frozen.',
    human='Use authors source ratings for yellow, with each evaluator able to rate multiple colours. Preserve scores per level and participant denominator. Reproduce author inclusion and full 11-colour aggregate, requiring absolute difference <=0.000001 for every matched object; else show mismatch, report all included submissions separately, do not claim author-filtered reference counts. Never infer one-vote per person or missing individual counts from rounded reference weights. No worker identifiers published.',
    primary='For each of 47 non-yellow families mark any original strict false-yellow in eight cells. Compare mean published normalized yellow weight among marked vs unmarked families. Directional permutation of family labels 49999 draws, add-one correction, seed 3202. Require positive gap >=0.10 in absolute share and p<=0.05 to call a substantial association. Show every marked family, both denominators, and the original yellow-rating distribution. Primary endpoint exploratory on exposed material. With fewer than 3 marked or 3 unmarked families mark insufficient. No inference about parameter storage.',
    coding='Before joining any reference or prompt, shuffle distinct output + EOS pairs by hash. Mask family, object field, ask/answer labels, score, counts and reference. A single model analyst has seen examples in earlier report and can infer language from the answer. Record a complete coding ledger. Code bare basic term, fine shade, mixed/multiple, qualified part/state, unsupported, or truncated (no semantic credit). Flag explicit yellow text in either language separately from unique affirmative yellow of the whole object (basic or clearly modified yellow e.g. pale yellow). Yellowish alone counts as fine/uncertain except as a modifier of another hue. Gold, amber, beige and orange alone remain separate. If compound has no unambiguous yellow head, abstain. Mark output language English/Chinese/mixed/unknown. Preserve never, negation and unresolved forms. Include raw bytes and original scoring. A colour in a list is a mention, never a uniquely asserted hue.',
    cells='For each frame/question/answer and for the long Chinese question especially, report non-yellow total and valid, strict yellow, unambiguous semantic yellow in either language and in requested language, raw yellow mentions, fine/multiple/qualified/unsupported/truncated and off-language. All semantics describe these exact strings, no new success rate for memory. Use source run plus case ID for 3D and token/raw data. Human references and model outputs kept separate.')

def history(token):
    checked_dir(OUT,160*2**20,operation='已归档黄色答词与逐人评分核验')
    c=Client(token_file=token)
    results=[]
    for k,v in [('method',METHOD),('q','黄色误报'),('q','逐人评分'),('q','无档案'),('q','答词的离线校准')]:
        r=c.request('/runs?'+urlencode({k:v,'limit':25}))
        results.append(dict(term=v,total=r['total'],runs=[[x['id'],x['plan']['title']] for x in r['items']]))
    parents={}
    for folder,keys in [(PARENT,INPUTS),(OUT.parent/'unaided_colour_answer_audit_v1',['conclusion.json','protocol.json'])]:
        ack=read(folder/'closeout.json');receipt=c.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert receipt['receipt_sha256']==ack['receipt'] and receipt['readback_verified']
        hashes={a['name']:a['sha256'] for a in receipt['artifacts']}
        selected={n:file_sha(folder/n) for n in keys}
        assert all(hashes[n]==v for n,v in selected.items())
        parents[ack['run']]=dict(files=selected,receipt=ack['receipt'])
    save(OUT/'history.json',dict(matches=results,parents=parents,why=WHY))
    print([(x['term'],x['total']) for x in results],flush=True)

def source():
    assert (OUT/'history.json').is_file()
    source={}
    for local,remote in FILES.items():
        with urlopen(BASE+remote,timeout=45) as response:
            data=response.read(16*2**20)
            assert not response.read(1)
        (OUT/local).write_bytes(data)
        source[local]={'url':BASE+remote,'sha256':file_sha(OUT/local)}
    save(OUT/'source.json',dict(revision=REV,files=source,article='https://aclanthology.org/2021.emnlp-main.63/'))
    print(list(lines(OUT/'ratings-source.jsonl')[0].keys()))

def freeze(token):
    hist=read(OUT/'history.json');assert hist['matches'][0]['total']==0
    prior=read(PARENT/'protocol.json');shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    deps={n:file_sha(ENTRY.with_name(n)) for n in ['unaided_yellow_calibration.py','unaided_yellow_rating_score.py']}
    selection=dict(rules=RULES,dependencies=deps,history=file_sha(OUT/'history.json'),source=file_sha(OUT/'source.json'))
    p=prior|dict(title='无档案物名的黄色误报、人类逐项评分与遮蔽答词复读',objective=WHY,principle=RULES['human'],
        hypothesis='出现严格黄色误报的物名具有更高的人类黄色权重；长中文题的多色或细色表述可能掩盖黄的提及。',
        criteria=RULES['primary'],alternatives=RULES['coding'],execution_args=['analyse'],entrypoint_sha256=file_sha(ENTRY),
        analysis=prior['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest(RULES),
        selection=selection,required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p)
    c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf);rid=read(PARENT/'closeout.json')['run']
    assert any(r['run_id']==rid and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
    assert not any('same_analysis_key' in r['reasons'] for r in pf['matches'])
    reg=c.start(pf,'unaided-yellow-ratings-'+digest(p)[:18],'analysis_only',WHY,rid);save(OUT/'registration.json',reg)
    shutil.copyfile(ENTRY,OUT/'test.py');print(reg['id'])

def masked():
    assert read(OUT/'registration.json')['state']=='running'
    values={(r['output'],r['eos']) for r in lines(PARENT/'case_results.jsonl')}
    rows=sorted([dict(key=digest([3202,t,e])[:16],output=t,eos=e) for t,e in values],key=lambda x:x['key'])
    write_lines(OUT/'masked.jsonl',rows)
    for i,r in enumerate(rows): print(i,int(r['eos']),repr(r['output']))

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='source':source()
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='masked':masked()
    elif sys.argv[1]=='analyse':
        from unaided_yellow_rating_score import analyse
        analyse()
