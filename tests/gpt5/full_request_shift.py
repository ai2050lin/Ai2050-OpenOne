"""Freeze a colour-request forecast before seeing the held nouns' colour-request outputs."""
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlencode

from neutral_request_material import D as TRAIN, PREVIOUS, TARGET, REQUEST, ROOT, MODEL, STEM, CUES, Client, read, save, file_sha, lines, checked_dir, write_lines, digest
from neutral_lexicon_transfer_material import D as PARENT
from unaided_colour_memory import runtime_identity, validate_plan
from transformers import AutoTokenizer

D=TRAIN.parent/'full_vocab_request_shift_v1'
METHOD='object-independent-full-request-shift.v1'
TITLE='同一个请求偏移能否从任意关联词预测物品的问色首词及完整词表'
WHY='从53个开放家族学习与物名无关的全词表请求偏移，在42个未参与拟合的历史物名上先实测关联词一臂并封存每题完整预测，再取得问色实答；比较原物不加偏移、共同问色分布和同类错名。'
ENTRY=Path(__file__).resolve()
DEPS=['full_request_shift_score.py','full_request_shift_capture.py','neutral_request_collect.py','unaided_colour_run.py',
      'unaided_colour_memory.py','neutral_request_material.py','real_object_color_atlas.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py']
RULE=dict(sample='All 21 prebound disjoint pairs from 3267. No family shared with 53 training subjects. Require exact same coarse category, absolute final token position and ID within every donor pair under the new frame. Two old train anchors per arm. No filtering by outcome. Parent families already exposed under other prompts.',
  estimator='Full 151936 dimensions float64. On exactly 53 train paired vocabularies subtract per-row mean logits then average centered color minus word. Forecast held color distribution by softmax of same noun word logits plus this frozen shift. Controls: raw own word distribution, arithmetic average of training color probabilities (KL-optimal constant on training), identical shift applied to preassigned matched wrong noun word logits. No held color output accessible until forecast hashes saved.',
  behaviour='Each arm >=85% natural EOS and exactly one lowercase ASCII word. Colour arm >=85% complete basic colour and >=65% human modal hue. Word arm >=75% complete word outside the unchanged parent colour inventory. No removal of errors. Per-arm two train sentinels must exactly reproduce full first BF16 logits and generated token sequence. Same single-GPU BF16 8x80, greedy cap16.',
  primary='Compute KL(actual colour || forecast), nats, complete vocab. Paired gain = baseline KL minus shift KL, average both members per frozen pair. Each of three comparisons: mean >=0.10 nat and two-sided Bonferroni 95% familywise bootstrap interval lower>0, 30000 resamples of 21 pairs, seed3268. All three and behaviour/technical gates needed for relative predictive gain. No bootstrap across vocab tokens.',
  adequacy='Separately flag accurate replacement only if relative gate passes and mean KL 95% bootstrap upper<=0.50 nat and first-token exact match >=75%. First-token greedy argmax, deterministic lowest ID at ties. Record all top tokens with ties, actual complete natural strings/EOS and frozen predictor top-token rank. Forecast is first step only; score literal equality of predicted first token decoded vs entire answer descriptively. No generated continuations from predictor.',
  evidence='New question outputs belong to previously used nouns; claims restricted to this prompt and model snapshot. External identity gate of 24 independent fact pairs separate. No causal interventions or parameter memory claims. Disk peak <=3GiB, serial GPU, readback of outputs, input alignment and field hashes.')
def prepare(token):
    checked_dir(D,3*2**30,operation=TITLE)
    c=Client(token_file=token)
    queries=[]
    for field,term in [('method',METHOD)]+[('q',v) for v in ('全词表偏移','统一请求偏移','关联词请求','实际首词','细色词')]:
        x=c.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=x['total'],items=[(v['id'],v['plan']['title']) for v in x['items']]))
    parents={}
    for f,names in [(PARENT,['next-history.json','pairs.jsonl','conclusion.json','protocol.json']),
                    (TRAIN,['seal.json','vocab.json','native-answers.jsonl','questions.jsonl','protocol.json','case_results.jsonl']),
                    (PREVIOUS,['population.json']), (TARGET,['questions.jsonl']),(REQUEST,['questions.jsonl'])]:
        rec=read(f/'server-receipt.json');remote=c.request('/runs/'+rec['run_id']+'/receipt?verify=true')
        assert remote['readback_verified'] and not remote['missing_core_roles'] and remote['receipt_sha256']==rec['receipt_sha256']
        hs={a['name']:a['sha256'] for a in remote['artifacts']}
        if f==TRAIN:names=names+list(read(f/'vocab.json')['files'])
        assert all(file_sha(f/n)==hs[n] for n in names)
        parents[f.name]=dict(id=remote['run_id'],receipt=remote['receipt_sha256'],files={n:hs[n] for n in names})
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parents=parents,increment=WHY))
    assert queries[0]['total']==0,'同方法已在中心登记，请复用'
    pop=read(PREVIOUS/'population.json')['table'];pairs=[(r['a'],r['b']) for r in lines(PARENT/'pairs.jsonl')]
    eligible=[k for pair in pairs for k in pair];assert len(set(eligible))==len(eligible)==42
    train=lines(TRAIN/'questions.jsonl');fit={r['family'] for r in train if r['condition']=='word'}
    assert len(fit)==53 and not fit & {pop[k]['family'] for k in eligible} and len({pop[k]['family'] for k in eligible})==42
    bound={}
    for folder in (TRAIN,TARGET,REQUEST):
        for q in lines(folder/'questions.jsonl'):
            if 'input_ids' in q:bound.setdefault(tuple(q['input_ids']),[]).append([folder.name,q['case_id']])
    oldref={q['id']:q for q in lines(TARGET/'questions.jsonl') if q['panel']=='reference'}
    tk=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    records=[];exact=[]
    for arm in ('word','color'):
        anchors=sorted([r for r in train if r['condition']==arm],key=lambda q:digest([3268,q['id']]))[:2]
        records.extend(dict(r,stage='old-anchor',anchor=True,arm=arm) for r in anchors)
        for k in eligible:
            t=pop[k];name=t['noun'];prompt=STEM.format(noun=name,request=arm)
            assert not set(re.findall('[a-z]+',prompt.lower()))&set(CUES)
            chat=tk.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            enc=tk(chat,add_special_tokens=False,return_offsets_mapping=True);seq=enc.input_ids
            a=chat.index('object called ')+len('object called ');b=a+len(name);assert chat[a:b]==name
            span=[i for i,(lo,hi) in enumerate(enc.offset_mapping) if hi>a and lo<b];sites=[span[0]-1,span[-1],span[-1]+1,len(seq)-1]
            assert len(seq)+16<=80 and len(span)>0 and chat[b]=='.'
            match=bound.get(tuple(seq),[]);exact+=match
            records.append(dict(id=k,case_id='vocabshift-'+digest([arm,k])[:18],family_id=t['family'],family=t['family'],noun=name,
                category=t['category'],frame=0,stage='historical-family-new-request',arm=arm,anchor=False,actual_input=chat,prompt=prompt,
                input_ids=seq,span=span,sites=sites,expected=oldref[k]['expected']))
    qmap={(r['arm'],r['id']):r for r in records if not r['anchor']}
    for k in eligible:
        w,col=(qmap[(s,k)]['input_ids'] for s in ('word','color'));assert len(w)==len(col)
        pos=[j for j,(a,b) in enumerate(zip(w,col)) if a!=b];assert len(pos)==1 and (w[pos[0]],col[pos[0]])==(3409,1894)
        for arm in ('word','color'):qmap[arm,k]['request_position']=pos[0]
    for a,b in pairs:
        i,j=(qmap[('word',k)] for k in (a,b))
        assert i['category']==j['category'] and len(i['input_ids'])==len(j['input_ids']) and i['input_ids'][-1]==j['input_ids'][-1]
    save(D/'material.json',dict(pairs=pairs,training=sorted(fit),held=eligible,history=file_sha(D/'history.json'),
        bound_exact_hits=exact,request_ids=[3409,1894],sizes=sorted({len(q['input_ids']) for q in records}),exposure=RULE['sample']))
    assert not exact,'现有父档中已有相同输入，须先复用原值'
    write_lines(D/'questions.jsonl',records)
    return c

def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    c=prepare(token)
    deps={k:file_sha(ROOT/k if '/' in k else ENTRY.with_name(k)) for k in DEPS}
    qh=file_sha(D/'questions.jsonl');base=read(TRAIN/'protocol.json');qs=lines(D/'questions.jsonl');code=file_sha(ENTRY)
    p=base|dict(title=TITLE,objective=WHY,hypothesis='不同物名的开放关联词分布加同一请求偏移，在新问色原题上可胜过三个基线。',
       principle=RULE['estimator'],criteria=RULE['primary']+' '+RULE['adequacy'],alternatives='问色共同词频、词汇联想、物名特异计算、输出格式及其他属性。',
       entrypoint_sha256=code,execution_args=['run'],dataset=base['dataset']|dict(id=METHOD,revision='1',case_count=len(qs),content_sha256=qh,questions_file_sha256=qh,
       split_manifest_sha256=file_sha(D/'material.json'),exposure=RULE['sample']),acquisition=base['acquisition']|dict(questions_file_sha256=qh,
       inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=digest([code,deps]),environment_sha256=digest(runtime_identity())),
       analysis=dict(method_version=METHOD,code_sha256=digest([code,deps]),scoring_sha256=deps['full_request_shift_score.py'],
       selection=dict(rules=RULE,dependencies=deps,choices=base['analysis']['selection']['choices'],history=file_sha(D/'history.json'),material=file_sha(D/'material.json')),
       required_artifact_roles=['case_results','questions','results','native_field']))
    validate_plan(p);save(D/'protocol.json',p);pf=c.preflight(p);save(D/'preflight.json',pf)
    assert not any(set(r['reasons'])&{'same_analysis_key','same_acquisition_key'} for r in pf['matches'])
    reg=c.start(pf,'fullshift-'+digest(p)[:18],'new_acquisition',WHY);save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py')
    print(reg['id'],len(qs),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':
        from full_request_shift_capture import run
        run()
