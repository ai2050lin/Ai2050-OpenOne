"""Frozen two-name retrieval diagnostic, with maximal independent family coverage."""
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch
import json,sys
import numpy as np
PROJECT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(PROJECT/'tests/gpt5'),str(PROJECT/'tests/glm5'),str(PROJECT)]
from dual_name_identity_colour import D as MATERIAL, ROOT, different, normalized, checked_dir, digest, file_sha, read, save, validate_plan
from fresh_flower_names import D as FLOWERS
import fresh_flower_qwen as native
from flag_band_sources import COLORS, rows, write_lines
from deploy.test_archive_client import runtime_identity

D=MATERIAL/'model';ENTRY=ROOT/'tests/gpt5/dual_name_qwen.py'
FRAMES=[
    'During a survey a botanist finds a plant called {name}. The plant is in full bloom under ordinary daylight. Which basic colour does its flower usually show?',
    'A grower keeps a specimen labelled {name}. A visitor asks about the usual colour of its open flowers, seen in daylight. What colour should the grower give?',
    'A flowering plant identified as {name} has reached its normal blooming stage. What basic colour is typical of its flowers in daylight?',
    'Consider a plant that field botanists call {name}. In natural light what is the usual colour of this species’ fully open blossoms?']
RULE=dict(sample='One primary representative per eligible independent botanical family per stage. When a four-name pair exists, use the preselected external pair: by seeded hash choose representative and include its partner only as a paired diagnostic. Otherwise prefer two real names with disjoint word sets then seeded hash with no Qwen scores. All old measured or sealed subjects/genera and the previous sealed families excluded upstream. Do not mix previously sampled families with never recorded ones without a separate count.',
    score='Two actual natural names of each species, two distinct phrasings within each stage; full greedy answer through EOS or twelve new tokens. Normalize by case/space and gray/grey equivalence. Preserve mixed, wrong and nonterminated answers. Separately compare each form, both correct, same answer and same wrong colour. Matched four-name pairs: both species correct under both names. Spell/whole-pool/family/genus predictors drawn only from archived external observations, excluding both panels. Different-colour partners are a type separation control. For representatives with another family of same reference colour: fixed cyclic exchange of secondary answers within that colour compares natural-name agreement vs unrelated equally coloured plants; it tests excess agreement and does not establish the location of knowledge.',
    gate='Alias-identity discovery requires >=12 independent families; BOTH frames each need primary and alternative accuracy >=70%, >=60% joint correct, >=90% strictly formatted separately for each name, and joint correctness >10 percentage points better than each paired-name global/family/genus/spelling predictor; one-sided 99% family bootstrap lower bound >0 for each (10,000 draws). Keep family and genus fallback depths and actual examples. Whole-family reserve also requires prespecified alias material capacity on both sides (there are only eleven remaining reserve families here). Four-name identity up to causal study separately requires 12 within-parent groups per stage and independent behavioural confirmation, no intervention in this diagnostic. Keep unused questions sealed; save exact native fields even on incorrect natural answers.',native=native.RULE['native'])

def versions():
    return native.chain_versions()|{f.relative_to(ROOT).as_posix():file_sha(f) for f in [ENTRY,ENTRY.with_name('fresh_flower_qwen.py'),ENTRY.with_name('dual_name_identity_colour.py'),ENTRY.with_name('fresh_flower_names.py')]}

def freeze():
    from transformers import AutoTokenizer
    checked_dir(D,2*2**30,operation='双名物种的完整作答和原场')
    mat=read(MATERIAL/'conclusion.json');assert mat['domains']['flowers']['stages']['discovery']['diagnostic']
    receipt=read(MATERIAL/'closeout.json');assert not receipt['missing']
    for n in ['panel.json','case_results.jsonl','conclusion.json']:assert file_sha(MATERIAL/n)==read(MATERIAL/'readback.json')[n]
    rs={r['case_id']:r for r in rows(MATERIAL/'case_results.jsonl') if r['domain']=='flowers' and not r['reasons']}
    pairs=read(MATERIAL/'panel.json');by=defaultdict(list)
    for r in rs.values():by[r['stage'],r['group']].append(r)
    selected=[];representatives=[];peer={}
    for (stage,fam),group in sorted(by.items()):
        candidate=next((p for p in pairs['flowers/'+stage] if p['group']==fam),None)
        if candidate:
            a,b=sorted((rs[candidate['a']],rs[candidate['b']]),key=lambda r:digest(['alias-anchor',r['entity']]))
            selected.extend([a,b]);representatives.append(a['entity']);peer.update({a['entity']:b['entity'],b['entity']:a['entity']})
        else:
            a=min(group,key=lambda r:(not different(*r['names']),digest(['alias-anchor',r['entity']])))
            selected.append(a);representatives.append(a['entity'])
    selected_names={r['entity'] for r in selected};prior=read(FLOWERS/'panel.json')
    excluded=selected_names|{r['taxon'] for li in prior.values() for r in li}
    src=read(FLOWERS/'species.json');orig_entities={r['taxon']:r for r in src};donors=[r for r in src if r['taxon'] not in excluded]
    fp=read(FLOWERS/'readback.json');assert file_sha(FLOWERS/'species.json')==fp['species.json']
    def mode(li):return max(COLORS,key=lambda c:sum(r['color']==c for r in li))
    global_mode=mode(donors);spell=[native.grams(r['name']) for r in donors]
    exchange={};groups=defaultdict(list)
    for r in selected:
        if r['entity'] in representatives:groups[r['stage'],r['expected']].append(r['entity'])
    for group in groups.values():
        li=sorted(group,key=lambda n:digest(['same-colour-control',n]))
        if len(li)>1:exchange.update({n:li[(i+1)%len(li)] for i,n in enumerate(li)})
    tok=AutoTokenizer.from_pretrained(native.F.B.MODEL,local_files_only=True);qs=[]
    for r in selected:
        n=r['entity'];obj=orig_entities[n];stage=r['stage'];fd=[d for d in donors if d['family']==r['group']];gd=[d for d in donors if d['genus']==r['parent']]
        for name,form in zip(r['names'],['primary','alias']):
            g=native.grams(name);j=min(range(len(donors)),key=lambda i:(-len(g&spell[i])/len(g|spell[i]),donors[i]['taxon']))
            for fr in (0,1):
                fid=fr+2*(stage=='confirm');prompt=FRAMES[fid].format(name=name)+'\nAnswer with one lowercase English basic colour word only, without punctuation.'
                assert not set(normalized(prompt).split())&set(COLORS+['grey'])
                chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                seq=tok(chat,add_special_tokens=False,return_offsets_mapping=True);start=chat.index(name,chat.index(prompt));span=[i for i,(a,b) in enumerate(seq.offset_mapping) if a<start+len(name) and b>start]
                assert span and span[-1]+1<len(seq.input_ids)-1
                # The two identity-control fields travel with the baseline definitions into case_results.
                controls=dict(global_mode=global_mode,family=mode(fd) if fd else global_mode,genus=mode(gd or fd) if gd or fd else global_mode,spelling=donors[j]['color'],representative=n in representatives,same_hue_entity=exchange.get(n),disjoint_words=different(*r['names']))
                qs.append(dict(case_id=f"{stage}/{obj['usda']}/{form}/{fr}",family_id=r['group'],family=r['group'],genus=r['parent'],taxon=n,previous_family=r['previous_family'],cohort=stage,stage=stage,frame=fr,frame_id=fid,form=form,noun=name,part='flower',refs=r['refs'],peer=peer.get(n),expected=r['expected'],color=r['expected'],card=None,source='species name only',position='last prompt token',prompt=prompt,actual_input=chat,input_ids=list(seq.input_ids),entity_tokens=span,landmarks=[span[-1],span[-1]+1,len(seq.input_ids)-1],baselines=controls,spelling_donor=donors[j]['taxon'],genus_backoff='genus' if gd else 'family' if fd else 'global'))
    qs.sort(key=lambda q:(q['stage']!='discovery',q['case_id']));assert len({q['case_id'] for q in qs})==len(qs)
    write_lines(D/'questions.jsonl',qs);h=file_sha(D/'questions.jsonl');orig=read(FLOWERS/'model/plan.json');v=versions()
    width=16*((max(len(q['input_ids']) for q in qs)+native.F.S.CAP+15)//16)
    cfg=orig['analysis']['selection']|dict(rules=RULE,versions=v,width=width,material_sha=file_sha(MATERIAL/'panel.json'),identities=file_sha(MATERIAL/'case_results.jsonl'),parent=mat['run'],capacity=mat['domains']['flowers']['alias_capacity'],older_material=file_sha(FLOWERS/'species.json'))
    p=orig|dict(title='同一植物换成第二个真名，能否同时报对花色？逐科自由作答与同色错配',objective='只给一种英文名称时，模型能否在同一物种的两种真名下都报告正确的花色，并超过属科和拼写先验？',principle=RULE['sample'],hypothesis=RULE['gate'],criteria=RULE['gate'],alternatives=RULE['score'],family_ids=['real-object-color','object-alias-four-way','unaided-part-color'],entrypoint_sha256=file_sha(ENTRY),
        dataset=orig['dataset']|dict(id='double-vernacular-novel-by-family',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest([(q['stage'],q['taxon'],q['family']) for q in qs]),exposure=RULE['sample']),
        acquisition=orig['acquisition']|dict(entrypoint_sha256=file_sha(ENTRY),questions_file_sha256=h,code_sha256=digest(v),inputs_sha256=digest([q['input_ids'] for q in qs]),environment_sha256=digest(runtime_identity()),generation=orig['acquisition']['generation']|dict(width=width)),
        analysis=orig['analysis']|dict(method_version='qwen-dual-name-within-class-transfer.v1',code_sha256=digest(v),scoring_sha256=digest(RULE),selection=cfg))
    validate_plan(p);save(D/'plan.json',p);print(Counter(q['stage'] for q in qs),'width',width,flush=True)

def evaluate(rs):
    result={}
    for fr in (0,1):
        group=[r for r in rs if r['frame']==fr];first={r['taxon']:r for r in group if r['form']=='primary'};other={r['taxon']:r for r in group if r['form']=='alias'}
        anchor=[(r,other[n]) for n,r in first.items() if r['baselines']['representative']]
        assert len(anchor)==len({r['family_id'] for r,_ in anchor})
        controls=['global_mode','family','genus','spelling'];diff=[];same=0;consistent_wrong=0;pair=[];exchange=[]
        for a,b in anchor:
            correct=a['correct'] and b['correct'];word=a['word'];match=word in COLORS and b['word']==word;same+=match;consistent_wrong+=match and not correct
            diff.append([int(correct)-int(a['baselines'][k]==b['baselines'][k]==a['expected']) for k in controls])
            fo=a['baselines']['same_hue_entity']
            if fo:exchange.append((match,word in COLORS and other[fo]['word']==word))
            if a['peer']:
                c=first[a['peer']];pair.append(correct and c['correct'] and other[a['peer']]['correct'])
        x=np.asarray(diff);n=len(anchor);rng=np.random.default_rng(31742026)
        gain=x.mean(0);lower=np.quantile(x[rng.integers(0,n,(10000,n))].mean(1),.01,axis=0)
        ca=sum(a['correct'] for a,b in anchor);cb=sum(b['correct'] for a,b in anchor);joint=sum(a['correct'] and b['correct'] for a,b in anchor);fmt=[sum(ab[i]['word'] in COLORS for ab in anchor) for i in (0,1)]
        result[fr]=dict(n=n,correct=[ca,cb],joint=joint,formatted=fmt,same=same,same_wrong=consistent_wrong,within_pairs=len(pair),all_four=sum(pair),swap_n=len(exchange),own=sum(v[0] for v in exchange),swapped=sum(v[1] for v in exchange),controls=controls,gain=gain.tolist(),lower99=lower.tolist(),previous_families=sum(a['previous_family'] for a,b in anchor),disjoint_word_sets=sum(a['baselines']['disjoint_words'] for a,b in anchor),
            passed=bool(n>=12 and min(ca,cb)>=.7*n and joint>=.6*n and min(fmt)>=.9*n and min(gain)>.1 and min(lower)>0))
    return result

def collect():
    with patch.multiple(native,MATERIAL=MATERIAL,versions=versions,evaluate=evaluate):
        native.collect()

if __name__=='__main__':(freeze if sys.argv[1]=='freeze' else collect)()
