"""Review the 37 sourced candidate identities, retaining all failed aliases and near pairs."""
from collections import defaultdict
from itertools import combinations
from human_typical_colour import OUT as SOURCE, SURVEYS, QWEN, WORDNET, WN_SHA, lines, read, save, file_sha, taxonomy, key, CUES

# Proposed interpretation, body/sense qualification and things that may require an explicit question.
# Frozen after reading the source names and WordNet definitions, without viewing new model answers.
SENSES={
 'aluminium foil':('aluminium_foil.n.01','whole','foil'), 'arctic fox':('arctic_fox.n.01','seasonal coat','mammal'),
 'aubergine':('aubergine.n.02','skin vs flesh','produce'), 'baking soda':('baking_soda.n.01','whole','food powder'),
 'bandage':('bandage.n.01','whole','medical supply'), 'basketball':('basketball.n.02','ball vs game','sports equipment'),
 'cherry blossoms':(None,'flower','flower'), 'chick':('chick.n.01','juvenile plumage','young bird'),
 'cigar':('cigar.n.01','whole','tobacco'), 'cinnamon':('cinnamon.n.03','bark vs ground spice','food powder'),
 'cocoa':('cocoa.n.02','powder vs drink','food powder'), 'cottage cheese':('cottage_cheese.n.01','whole','cheese'),
 'daffodil':('daffodil.n.01','flower vs whole plant','flower'),'dandelion':('dandelion.n.01','bloom vs seed head','flower'),
 'duckling':('duckling.n.02','juvenile plumage','young bird'), 'feces':('feces.n.01','whole','bodily excretion'),
 'feta cheese':(None,'whole','cheese'), 'iceberg':('iceberg.n.01','ice vs lettuce','ice formation'),
 'lady bug':('ladybug.n.01','wing covers and spots','insect'),'locust':('locust.n.01','insect vs tree','insect'),
 'matcha':(None,'powder vs drink','food powder'),'panther':('panther.n.02','melanistic sense vs other cats','mammal'),
 'penny':('penny.n.02','country and coin surface','coin'),'plants':('plant.n.02','leaf vs organism','plant'),
 'plum':('plum.n.02','skin vs flesh','produce'),'rainclouds':('rain_cloud.n.01','whole','cloud'),
 'rainforest':('rainforest.n.01','canopy vs whole scene','forest'),'sails':('sail.n.01','whole','sailing equipment'),
 'scrambled eggs':('scrambled_eggs.n.01','whole','prepared food'),'snow leopard':('snow_leopard.n.01','coat and spots','mammal'),
 'socks':('sock.n.01','whole','garment'),'sports car':('sports_car.n.01','whole','vehicle'),
 'turnip':('turnip.n.02','skin vs flesh','produce'),'urine':('urine.n.01','whole','bodily excretion'),
 'wardrobe':('wardrobe.n.01','cabinet vs collection of clothes','furniture'),'yield sign':(None,'country and sign region','road sign'),
 'yoghurt':('yoghurt.n.01','plain vs flavored','cultured dairy')}

def review_pairs():
    idx,syn,_,_=taxonomy();assert file_sha(WORDNET/'wordnet.zip')==WN_SHA
    candidates={r['noun']:r for r in lines(SOURCE/'case_results.jsonl') if r['strict_candidate']}
    assert set(candidates)==set(SENSES)
    seen=set()
    for d in [*SURVEYS,QWEN]:
        rc=read(d/'server-receipt.json');hashes={v['name']:v['sha256'] for v in rc['artifacts']}
        assert all(file_sha(d/f)==hashes[f] for f in ('questions.jsonl','case_results.jsonl'))
        valid={r['case_id'] for r in lines(d/'case_results.jsonl') if isinstance(r.get('output'),str) or r.get('generated_ids')}
        seen.update(key(r['noun']) for r in lines(d/'questions.jsonl') if r['case_id'] in valid)
    rows={}
    for n,(sense,scope,group) in SENSES.items():
        aliases=[]
        if sense:
            lemmata,_,gloss,_=syn[idx[sense]]
            for l in lemmata:
                w=key(l)
                if w==n:continue
                issues=[]
                if w in seen:issues.append('旧实测名称')
                if any(c in w for c in CUES):issues.append('名称含色彩线索')
                if w.replace(' ','')==n.replace(' ','') or {w,n}<=set(['aluminum foil','aluminium foil','yogurt','yoghurt','yoghourt','rain forest','rainforest','sport car','sports car']):issues.append('拼写或分词变体')
                if '_' in l and any(z[:1].isupper() for z in l.split('_')):issues.append('专名或分类学名待核')
                aliases.append(dict(name=w,reasons=issues))
        else:gloss=None
        rows[n]=dict(name=n,reference=candidates[n]['external'],sense=sense,definition=gloss,scope=scope,group=group,
            source=candidates[n]['refs'],aliases=aliases,usable_alias=[a['name'] for a in aliases if not a['reasons']])
    edges=[]
    for (a,x),(b,y) in combinations(sorted(rows.items()),2):
        if x['group']!=y['group']:continue
        reasons=[]
        if x['reference']==y['reference']:reasons.append('同色')
        if not all(v['sense'] for v in (x,y)):reasons.append('缺明确词义')
        if not all(v['scope']=='whole' for v in (x,y)):reasons.append('部位、状态或词义待消歧')
        if not all(v['usable_alias'] for v in (x,y)):reasons.append('至少一端缺可用异名')
        if any({a['name'] for a in v['aliases'] if '旧实测名称' in a['reasons']} for v in (x,y)):reasons.append('同义项出现旧实测名称，需按身份排除或复核')
        edges.append(dict(names=[a,b],group=x['group'],colours=[x['reference'],y['reference']],reasons=reasons))
    return dict(rows=list(rows.values()),edges=edges,local_candidates=[e for e in edges if not e['reasons']],
        confirmed_fresh_pairs=0,note='组别和所指为人工材料审查；可用异名仅表示通过词形筛选的同义项候选。未检查全部中心或封存家族，不认定独立。')
