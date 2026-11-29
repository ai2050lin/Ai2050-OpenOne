"""Change one attribute token, then cancel shared lexical preferences across two objects."""
from itertools import combinations
from pathlib import Path
import shutil
import sys
from unittest.mock import patch
from unaided_attribute_history import D,PARENT,METHOD,WHY
from unaided_colour_memory import ROOT,MODEL,FRAMES,COLORS,checked_dir,digest,file_sha,lines,read,save,validate_plan,write_lines,Client,runtime_identity

ENTRY=Path(__file__).resolve()
SUFFIX=['. The exercise concerns the ordinary appearance of that object. What is its typical {attribute}? Reply with just one English word.',
        '. Think of an ordinary example as it would appear in everyday life. Describe its usual {attribute} in a single English word.']
RULE=dict(panel='Use all 175 previously named no-context object IDs irrespective of Qwen answers. Construct disjoint pairs in the same known WordNet noun lexfile, different human CoDa modal colours and different old connected families. Match number of name tokens in both phrasings. Sort eligible pairs by digest of [3194, sorted IDs], greedily reserve both families globally. No Qwen outcome enters the pairing. No independent unseen identities asserted. New natural questions differ by exactly one colour/shape request token within each name and frame. No cues or alternatives in input.',
    target='Let L(o,q,c) denote logsumexp of native first-step logits over frozen spellings for colour c. For pair A:a, B:b the identity separation I(q)=[L(A,q,a)-L(A,q,b) + L(B,q,b)-L(B,q,a)]/2. Primary D=I(colour)-I(shape). Any additive object-independent query-by-colour preference cancels. Equal-length one-token change and same-position reads in each frame. Shape is a negative attribute control; no claim of correct shape knowledge. A common nonlinear sharpening can still produce positive D; record it as a competing explanation.',
    gate='Per frame: >=24 disjoint object pairs, >=65% colour prompts generate reference basic colour and EOS, >=85% generate a basic colour and EOS; >=75% shape prompts produce a nonempty answer ending naturally and not exclusively a basic colour. Pairwise technical equality of B20 after and B39 after at pre-name, last name, and following period at same padded indices, plus matched tokens and all native readback. If technical gate fails, no primary promotion. In each frame mean D>=0.25 logit, at least 60% D>0, and for both together min of paired bootstrap mean differences has one-sided 95% lower bound above zero (10000 joint pair draws seed 3194). All families and counterexamples retained. Under p=.75 a 24-pair single-sided sign test with rejection >=17 wins has ~76% power; real compound gate and correlations can reduce power.',
    scale='Secondary discriminator for global multiplicative sharpening: in each prompt center the eleven logsumexp values and divide by Euclidean length (zero maps to zero). Repeat I and D in the normalized coordinates and report joint lower bound and count >0. Interpret a raw positive effect surviving this comparator as a relative change within eleven colour words. This remains compatible with task-dependent readout.',
    mechanistic='Purely observational native-weights study, no weights or activations patched. Entity prefix is identical for the two requests, no archive/colour examples. If positive, isolate when later positions start to use name-specific information in new names. An earlier negative B20 decoder gate is retained. No formal passage from this paired behaviour to persistent parameter storage.')

def register(token):
    from transformers import AutoTokenizer
    hist=read(D/'history.json');old=read(PARENT/'protocol.json')
    assert not hist['queries'][0]['total'] and file_sha(PARENT/'questions.jsonl')==hist['files']['questions.jsonl']
    source=[r for r in lines(PARENT/'questions.jsonl') if r['frame']==0]
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    candidates=[]
    for a,b in combinations(source,2):
        if a['family_id']==b['family_id'] or a['expected']==b['expected']:continue
        if a['category']=='unknown' or a['category']!=b['category'] or len(a['span'])!=len(b['span']):continue
        key=digest([3194,sorted([a['id'],b['id']])])
        candidates.append((key,a,b))
    used=set();pairs=[];qs=[]
    for key,a,b in sorted(candidates,key=lambda x:x[0]):
        if {a['family_id'],b['family_id']}&used:continue
        used.update([a['family_id'],b['family_id']]);pair=key[:16]
        pairs.append(dict(pair=pair,a=a['id'],b=b['id'],a_family=a['family_id'],b_family=b['family_id']))
        for v,other in ((a,b),(b,a)):
            for f,(prefix,_) in enumerate(FRAMES):
                arms=[]
                for attr in ('color','shape'):
                    prompt=prefix+v['noun']+SUFFIX[f].format(attribute=attr)
                    chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
                    start=chat.index(prompt)+len(prefix);end=start+len(v['noun']);span=[j for j,(x,y) in enumerate(enc.offset_mapping) if x<end and y>start]
                    assert enc.offset_mapping[span[-1]+1]==(end,end+1) and len(span)==len(v['span'])
                    arms.append(dict(case_id=f"{pair}/{v['id']}/{f}/{attr}",id=v['id'],noun=v['noun'],frame=f,
                        stage='diagnostic',family_id=v['family_id'],pair=pair,category=v['category'],other=other['expected'],
                        expected=v['expected'],attribute=attr,reference=v['reference'],span=span,sites=[span[0]-1,span[-1],span[-1]+1,len(enc.input_ids)-1],
                        input_ids=enc.input_ids,prompt=prompt,actual_input=chat))
                assert arms[0]['sites']==arms[1]['sites']
                delta=[i for i,(x,y) in enumerate(zip(arms[0]['input_ids'],arms[1]['input_ids'],strict=True)) if x!=y]
                assert len(delta)==1 and delta[0]>span[-1]+1 and all(tok.decode([r['input_ids'][delta[0]]]).strip()==r['attribute'] for r in arms)
                for r in arms:r['changed_position']=delta[0]
                qs.extend(arms)
    assert len(pairs)>=24
    checked_dir(D,3*2**30,operation='标准属性请求无提示物对')
    save(D/'pairs.json',pairs);write_lines(D/'questions.jsonl',qs)
    h=file_sha(D/'questions.jsonl');code=file_sha(ENTRY)
    dep={n:file_sha(ENTRY.with_name(n)) for n in ['unaided_colour_run.py','unaided_attribute_score.py','unaided_attribute_history.py','unaided_colour_memory.py','real_object_color_atlas.py']}
    dep['tests/glm5/kv_bf_q14.py']=file_sha(ROOT/'tests/glm5/kv_bf_q14.py')
    width=(max(len(r['input_ids']) for r in qs)+23)//16*16
    plan=old|dict(title='无档案同物名只改一词：问颜色或形状时的对象特异色词竞争',objective=WHY,
        principle=RULE['target'],hypothesis='询问颜色比询问形状更能拉开同类异色物对各自的参照色。',alternatives=RULE['scale'],criteria=RULE['gate'],
        entrypoint_sha256=code,family_ids=['real-object-color','unaided-colour-retrieval','matched-attribute-request'],
        dataset=old['dataset']|dict(id=METHOD,content_sha256=h,questions_file_sha256=h,case_count=len(qs),split_manifest_sha256=file_sha(D/'pairs.json'),exposure=RULE['panel']),
        acquisition=old['acquisition']|dict(questions_file_sha256=h,inputs_sha256=digest([r['input_ids'] for r in qs]),seed=3194,
            environment_sha256=digest(runtime_identity()),entrypoint_sha256=code,code_sha256=digest(dep),generation=old['acquisition']['generation']|dict(width=width)),
        analysis=old['analysis']|dict(method_version=METHOD,code_sha256=digest(dep),scoring_sha256=digest(RULE),
            selection=dict(rules=RULE,choices=old['analysis']['selection']['choices'],history=file_sha(D/'history.json'),dependencies=dep)))
    validate_plan(plan);save(D/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf);assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'unaided-attribute-'+digest(plan)[:18],'new_acquisition',WHY,hist['parent'])
    save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py');print(reg['id'],len(pairs),'pairs',len(qs),'prompts',width,'width',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='run':
        import unaided_colour_run as runner
        with patch.object(runner,'D',D),patch.object(runner,'ENTRY',ENTRY):runner.collect()
