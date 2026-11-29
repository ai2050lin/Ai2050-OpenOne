"""Can the subject state predict typical colour before the question mentions colour?"""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import re
import shutil
import sys

from unaided_colour_history import D,METHOD,WHY
from within_class_colour import ROOT,SOURCE,OUT as WORDNET,WN_SHA,Client,checked_dir,digest,file_sha,read,save,validate_plan,write_lines
from real_object_color_material import COLORS
from deploy.test_archive_client import runtime_identity

ENTRY=Path(__file__).resolve()
MAT=D.parent/'real_object_color_atlas_v1'
MODEL=ROOT/'models/hf/Qwen3-14B'
CUES=tuple(COLORS)+('grey','golden','gold','silver','bronze','ivory','crimson','scarlet','violet','beige','maroon','teal','amber','turquoise','indigo','magenta','coral','salmon','lime','peach','lavender','lilac','ruby','emerald','sapphire','chestnut','charcoal')
FRAMES=[
    ('During a vocabulary exercise, a reader encounters the following everyday object name: ',' Its usual appearance is familiar to many people. In ordinary daylight, what is its most typical color? Answer with one lowercase English basic color word only.'),
    ('A speaker has been asked to describe an item from everyday life. The item under discussion is the following: ',' Think about an ordinary example. Which basic hue is most typical of it? Respond with just one lowercase English color word.')]
RULE=dict(material='Use all distinct CoDa Single identities with unique typical colour and human modal share >=.50, English alphabet/space/hyphen names only, excluding literal colour and common colour-name cues (frozen list), duplicate names excluded. Reference is a human judgement of typical appearance. No colour names, examples, photos, records or alternatives supplied. First mention of the attribute is after a shared period following the subject. Both frames are new; names can occur in the earlier survey.',
    partition='Connected components on exact last normalized name word OR same WordNet 3.0 first noun sense immediate hypernym (all direct hypernyms); choose first lexical sense as coarse label, missing explicit. Both wordings and all components stay on one side. SHA256 via project digest of [3193,sorted name list], modulo 100 <60 fits, remaining groups evaluate. No outcome-dependent split.',
    primary='At last subject token after B20 (zero-based) predict human typical-colour mode via globally centered unit-length linear kernel ridge regression to one-hot targets, penalty 1, training means only. Fit one frame on fit families, apply to other frame on eval families; reverse. Compare train majority, coarse WordNet lexfile mode with majority fallback, 5-nearest character trigrams, same-budget mean name-token embedding ridge and last-token embedding ridge. Raw accuracy and mean per independent family reported. Other boundaries/positions/control before name are secondary. Include actual MLP write and its incoming post-attention residual separately. No target, answer or evaluation scores at fit.',
    gate='At least 24 evaluation families, >=4 reference colours. On both evaluation wordings, model produces single basic colour and EOS in >=85% and matches human mode >=65% (case-weighted). For primary decoding, family-weighted hit gain over every preset baseline >=.05 with simultaneous one-sided 95% family bootstrap lower bound for minimum across both wordings and all baselines >0 (10000 draws seed 3193). Technical checks: fixed within-frame identical pre-name prefix; causal-visible intervals; frozen snapshot and tokenizer; B20 pre+actual native down write bitwise equals post; same original raw vector yields saved first-token ID and eleven colour scores. Negative pre-name embedding identical; report BF16 deviations in deeper pre-name states without treating them as semantic. No collapse of abstentions into correct.',
    next='If both behaviour and prediction pass, register independent same-category different-colour pairs of unused identities and unseen wordings, predeclare mediation at name-span MLP vs later re-reading in the query, equal-dose controls and native rescue. No inference of storage location from decoding. If failed retain errors and do not promote or intervene on selected positives.',
    scope='Observe current fixed weights, no training history, cross-model or permanence claim. Store native BF16 at pre-name, name, period, final for the chosen boundaries; other layers and rows missing by design. Data from prior published CoDa reference. One local GPU. Peak new disk 3 GiB, padded batch 8, greedy at most 8 new tokens.')

def lines(p):return [__import__('json').loads(l) for l in p.open(encoding='utf8')]

def group_material():
    source=MAT/'model-objects.jsonl'
    assert file_sha(source)==read(SOURCE/'external-inventory.json')['files'][source.name]
    assert file_sha(WORDNET/'wordnet.zip')==WN_SHA
    with ZipFile(WORDNET/'wordnet.zip') as z:
        nouns={}
        for l in z.read('wordnet/index.noun').decode('ascii').splitlines():
            if l.startswith(' ') or not l:continue
            v=l.split();nouns[v[0]]=v[-int(v[2])]
        attributes={}
        for l in z.read('wordnet/data.noun').decode('ascii').splitlines():
            if l.startswith(' ') or not l:continue
            v=l.split('|',1)[0].split();i=4+2*int(v[3],16)
            parents=[v[j+1] for j in range(i+1,i+1+4*int(v[i]),4) if v[j] in ('@','@i') and v[j+2]=='n']
            attributes[v[0]]=(v[1],parents)
    data=[r for r in lines(source) if r['source']=='CoDa']
    duplicates=Counter(r['noun'] for r in data)
    result=[];excluded=[]
    for r in data:
        name=r['noun'];label=r['label'];highest=max(label)
        reason=('not Single' if r['group']!='Single' else 'weak/tied human typical colour' if highest<.5 or label.count(highest)!=1 else
                'name spelling or colour cue' if not re.fullmatch('[a-z]+(?:[ -][a-z]+)*',name) or any(c in name for c in CUES) else
                'duplicate literal name' if duplicates[name]!=1 else '')
        if reason:
            excluded.append(dict(id=r['id'],name=name,reason=reason));continue
        lex,parents=attributes.get(nouns.get(name.replace(' ','_')),('unknown',[]))
        result.append(dict(id=r['id'],noun=name,expected=COLORS[label.index(highest)],reference=label,original_split=r['split'],
            category=lex,parents=parents,keys=['name:'+re.split('[ -]',name)[-1]]+['parent:'+p for p in parents]))
    groups=[]
    for r in result:
        keys=set(r['keys']);connected=[g for g in groups if g[0]&keys]
        members=[r]
        for g in connected:
            keys.update(g[0]);members+=g[1];groups.remove(g)
        groups.append((keys,members))
    for _,members in groups:
        h=digest([3193,sorted(r['noun'] for r in members)])
        for r in members:r.update(family_id=h[:16],stage='fit' if int(h[:12],16)%100<60 else 'eval')
    return sorted(result,key=lambda r:r['id']),excluded

def register(token):
    from transformers import AutoTokenizer
    checked_dir(D,3*2**30,operation='冻结无资料物名颜色记忆实验')
    history=read(D/'history.json');assert history['matches'][0]['total']==0
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    items,excluded=group_material();qs=[];prefixes={}
    for r in items:
        for f,(prefix,suffix) in enumerate(FRAMES):
            prompt=prefix+r['noun']+'.'+suffix
            chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
            start=chat.index(prompt)+len(prefix);end=start+len(r['noun'])
            span=[j for j,(a,b) in enumerate(enc.offset_mapping) if a<end and b>start]
            period=span[-1]+1
            assert enc.offset_mapping[period]==(end,end+1) and chat[end]=='.'
            assert prefixes.setdefault(f,enc.input_ids[:span[0]])==enc.input_ids[:span[0]]
            assert not any(w in chat[:end].lower().split() for w in ['color','colour','hue'])
            qs.append(r|dict(case_id=r['id']+'/q'+str(f),frame=f,input_ids=enc.input_ids,span=span,sites=[span[0]-1,span[-1],period,len(enc.input_ids)-1],
                         prompt=prompt,actual_input=chat))
    write_lines(D/'questions.jsonl',qs);write_lines(D/'excluded.jsonl',excluded)
    h=file_sha(D/'questions.jsonl');code=file_sha(ENTRY)
    dep={n:file_sha(ENTRY.with_name(n)) for n in ['unaided_colour_run.py','unaided_colour_score.py','unaided_colour_history.py','real_object_color_atlas.py']}
    dep['tests/glm5/kv_bf_q14.py']=file_sha(ROOT/'tests/glm5/kv_bf_q14.py')
    width=((max(len(q['input_ids']) for q in qs)+8+15)//16)*16
    old=read(SOURCE/'protocol.json')
    plan=old|dict(title='询问颜色之前的物名原态能否预报典型色：无档案、无色词、跨名称家族',objective=WHY,alternatives=RULE['primary'],
        hypothesis='典型颜色在中层物名残差中可解码，超过词形、粗类别和静态嵌入，并与问后行为相符。',principle=RULE['material'],criteria=RULE['gate'],
        family_ids=['real-object-color','unaided-colour-retrieval'],entrypoint_sha256=code,execution_args=['run'],
        dataset=dict(id=METHOD,revision='v1',content_sha256=h,questions_file_sha256=h,case_count=len(qs),split_manifest_sha256=digest(items),exposure=RULE['partition']+' Previously measured object names, new Qwen prompts and metric.'),
        acquisition=old['acquisition']|dict(questions_file_sha256=h,inputs_sha256=digest([q['input_ids'] for q in qs]),seed=3193,environment_sha256=digest(runtime_identity()),entrypoint_sha256=code,code_sha256=digest(dep),
            generation=dict(script_args=['run'],max_new_tokens=8,greedy=True,batch=8,width=width,thinking=False),
            capture=dict(layers=[0,20,39],readouts=['pre-name','last subject token','following literal period','last prompt token'],
              boundary='Embedding (including mean over subject span); native layer B20 attention residual, actual MLP write and summed residual; final B39 block output.')),
        analysis=dict(method_version=METHOD,scoring_sha256=digest(RULE),code_sha256=digest(dep),selection=dict(rules=RULE,dependencies=dep,
            choices=old['analysis']['selection']['choices'],source_sha=file_sha(MAT/'model-objects.jsonl'),history=file_sha(D/'history.json'),wordnet=WN_SHA),
            required_artifact_roles=['questions','results','case_results','native_field']))
    validate_plan(plan);save(D/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf);assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'unaided-before-question-'+digest(plan)[:16],'new_acquisition',WHY,read(SOURCE/'server-receipt.json')['run_id'])
    save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py')
    print('Registered',reg['id'],len(items),'objects',len(qs),'prompts',width,'width',Counter(r['stage'] for r in items),
          {s:len({r['family_id'] for r in items if r['stage']==s}) for s in ('fit','eval')},flush=True)

if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='run':
        from unaided_colour_run import collect
        collect()
