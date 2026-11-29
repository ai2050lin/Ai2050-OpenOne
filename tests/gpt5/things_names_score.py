from collections import Counter,defaultdict
from difflib import SequenceMatcher
from itertools import combinations
import gzip,json,re
from normed_object_names import ROOT,BASE,OUT,read,save,lines,write_lines,file_sha
from within_class_colour import taxonomy
from real_object_color_material import COLORS,OUT as CODA

def norm(x):return ' '.join(re.sub(r'[-_]+',' ',str(x).strip().casefold()).split())
def gz(n):
    with gzip.open(OUT/n,'rt',encoding='utf8') as stream:yield from map(json.loads,stream)
def variant(a,b):
    x,y=sorted([re.sub('[^a-z]','',a),re.sub('[^a-z]','',b)],key=len)
    return (not x or x==y or y.startswith(x) or (len(x)>=4 and x[:4]==y[:4] and SequenceMatcher(None,x,y).ratio()>=.70)
            or SequenceMatcher(None,x,y).ratio()>=.83 or frozenset((x,y)) in (frozenset(('tv','television')),frozenset(('bike','bicycle')),frozenset(('fridge','refrigerator'))))
CUES=set(COLORS)|set('grey silver golden gold scarlet crimson violet lilac azure ivory beige turquoise teal amber maroon colour color'.split())
def outcomes(names,refs):
    out={}
    for name in names:
        for r in refs.get(name,[]):
            key=(r['source'],r['id'])
            out[key]=r
    return list(out.values())

def analyse():
    plan=read(OUT/'protocol.json');sel=plan['analysis']['selection'];h=read(OUT/'history.json')
    assert file_sha(OUT/'history.json')==sel['history'] and all(file_sha(ROOT/'tests/gpt5'/n)==sha for n,sha in sel['deps'].items())
    src=read(OUT/'source-files.json')
    from hashlib import sha256
    for table in src['tables']:
        with gzip.open(OUT/table['file'],'rb') as f:assert sha256(f.read()).hexdigest()==sel['local_projection_sha'][table['file']]
    def parent(k,n):
        v=h['parents'][k];p=ROOT/v['folder']/n;assert file_sha(p)==v['files'][n];return p
    idx,syn,canonical,_=taxonomy();wn=defaultdict(set)
    for off,(lemmas,*_) in syn.items():
        for w in lemmas:wn[norm(w)].add(off)
    concepts=list(gz('local-object-ids.jsonl.gz'));words=Counter(norm(r['Word']) for r in concepts)
    names=defaultdict(Counter);images=defaultdict(Counter);nimage=Counter();alts=defaultdict(set);stats=Counter()
    seen=set()
    for r in gz('local-image-labels.jsonl.gz'):
        key=r['uniqueID'];img=r['index'];assert img not in seen;seen.add(img)
        raw=r['nameability_label1'].strip()
        if raw.lower() in ('na','nan','','n/a'):stats['missing']+=1;continue
        tags=[norm(t) for t in raw.split(',') if t.strip()];decl=r['nameability_N-ratings']
        if not tags or decl in ('','nan','NA') or len(tags)!=float(decl):
            stats['mismatch']+=1;continue
        nimage[key]+=1;names[key].update(tags);images[key].update(set(tags));stats['usable_images']+=1
        for token in r['nameability_alternative-label'].split(','):
            if token.strip().casefold() not in ('','nan','na'):alts[key].add(norm(token))
    reference=defaultdict(list)
    assert file_sha(CODA/'model-objects.jsonl')==sel['coda']
    for r in lines(CODA/'model-objects.jsonl'):
        if r['source']!='CoDa':continue
        order=sorted(range(len(COLORS)),key=lambda i:-r['label'][i]);a,b=order[:2];strength=r['label'][a]
        reference[norm(r['noun'])].append(dict(source='CoDa',id=r['id'],name=r['noun'],color=COLORS[a],share=strength,
            strong=strength>=.70 and strength-r['label'][b]>=.20,scope='typical object, unspecified part'))
    for q in lines(parent('human','questions.jsonl')):
        for v in q['refs']:
            strong=(v['source']=='memory' or (v['agreement'] is not None and v['agreement']>=70)) and not v.get('uncertain') and not v.get('scope') and v['label'] in COLORS
            reference[norm(v['name'])].append(dict(source=v['source'],id=v['index'],name=v['name'],color=v['label'],share=v['agreement'],strong=bool(strong),scope=v.get('scope') or 'typical object, unspecified part'))
    replay=defaultdict(list)
    for r in lines(parent('fork','case_results.jsonl')):
        replay[norm(r['name'])].append(dict(id=r['case_id'],name=r['name'],answer=r['answer'],source_run=r['run'],part=r['part']))
    exposure=set(replay)
    for q in lines(parent('coda','questions.jsonl')):exposure.add(norm(q['noun']))
    for v in lines(parent('fork','identity-crosswalk.jsonl')):exposure.update(norm(x) for x in v['names'])
    out=[]
    for c in concepts:
        uid=c['uniqueID'];word=norm(c['Word']);off=c['WordNet ID'].removeprefix('n')
        valid=off in syn and idx.get(c['Wordnet ID4'])==off
        total=names[uid].total();counts=names[uid];pics=images[uid];threshold=lambda n:counts[n]>=5 and pics[n]>=3 and total>0 and counts[n]/total>=.10
        evidence=lambda w:dict(name=w,votes=counts[w],images=pics[w],fraction=counts[w]/total if total else None)
        parents=syn[off][1] if valid else []
        parent_id=canonical.get(parents[0],parents[0]) if len(parents)==1 and not syn[off][3] else None
        reasons=[];aliases=[];non=[]
        if not valid:reasons.append('无一致的 WordNet 义项 ID')
        if not threshold(word):reasons.append('主名跨图使用未达门')
        if words[word]>1:reasons.append('主名对应多个 THINGS 概念')
        if CUES.intersection(word.split()):reasons.append('主名带有颜色线索')
        for alt,cnt in counts.most_common():
            if alt==word or not threshold(alt):continue
            failures=[]
            if not valid or off not in wn.get(alt,set()):failures.append('不属于已定同一义项')
            elif len(wn[alt])!=1:failures.append('异名有多个名词义项')
            if words.get(alt):failures.append('另有同名 THINGS 概念')
            if variant(word,alt) or alt in alts[uid]:failures.append('拼写或简称')
            if CUES.intersection(alt.split()):failures.append('色词')
            if failures:non.append(evidence(alt)|dict(reasons=failures))
            else:aliases.append(evidence(alt))
        if not aliases:reasons.append('无跨图达门且通过词义检查的第二名')
        if not parent_id:reasons.append('缺唯一直接上位词')
        lex=[word]+[a['name'] for a in aliases];refs=outcomes(lex,reference)
        strong=[v for v in refs if v['strong']];colors={v['color'] for v in strong}
        color=next(iter(colors)) if len(colors)==1 else None
        if not color:reasons.append('缺强颜色调查' if not colors else '强颜色来源冲突')
        corroborated=len({v['source'] for v in strong})>=2 and bool(color)
        out.append(dict(case_id=uid,name=word,synset=c['Wordnet ID4'],parent=parent_id,canonical=evidence(word),total_votes=total,
              n_images=nimage[uid],aliases=aliases,rejected=non,refs=refs,colour=color,corroborated=corroborated,reasons=reasons,
              known_prior_names=[n for n in lex if n in exposure],old_cases=[x for n in lex for x in replay.get(n,[])],model_measured=False))
    def pairs(rows):
        groups=defaultdict(list)
        for r in rows:groups[r['parent']].append(r)
        result=[]
        for p,group in sorted(groups.items()):
            opts=sorted((a['case_id'],b['case_id']) for a,b in combinations(sorted(group,key=lambda x:x['case_id']),2) if a['colour']!=b['colour'])
            if opts:result.append(dict(parent=p,representative=list(opts[0]),possible=opts))
        return result
    usable=[r for r in out if not r['reasons']];confirmed=[r for r in usable if r['corroborated']]
    panels={'single_or_more':pairs(usable),'corroborated':pairs(confirmed),'corroborated_no_known_exposure':pairs([r for r in confirmed if not r['known_prior_names']])}
    reasons=Counter(reason for r in out for reason in r['reasons'])
    s=dict(concepts=len(out),images=dict(stats),rating_images=sum(nimage.values()),votes=sum(r['total_votes'] for r in out),canonical_gate=sum('主名跨图使用未达门' not in r['reasons'] for r in out),
        with_lexical_alias=sum(bool(r['aliases']) for r in out),valid_any=len(usable),valid_corroborated=len(confirmed),
        parent_counts={k:len(v) for k,v in panels.items()},exclusions=reasons,prior_replay=sum(bool(r['old_cases']) for r in out),
        threshold=24,new_model_runs=0,eligible_confirmed=0)
    assert len(out)==1854 and sum(stats.values())==len(seen)==27961
    write_lines(OUT/'case_results.jsonl',out);save(OUT/'pairs.json',panels);save(OUT/'conclusion.json',s)
    print(json.dumps(s,ensure_ascii=False),flush=True)
