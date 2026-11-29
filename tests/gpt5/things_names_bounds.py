"""Post-freeze upper bounds; none of the optimistic assignments are observed aliases."""
from collections import defaultdict,Counter
from itertools import combinations
from difflib import SequenceMatcher
from things_names_score import gz,norm,variant,CUES
from normed_object_names import OUT,BASE,ROOT,read,save,lines
from within_class_colour import taxonomy
from real_object_color_material import COLORS,OUT as CO

def check():
    data=lines(OUT/'case_results.jsonl');idx,syn,canon,_=taxonomy();wordids=Counter(r['name'] for r in data)
    refs=defaultdict(dict)
    for r in lines(CO/'model-objects.jsonl'):
        if r['source']!='CoDa':continue
        vals=r['label'];order=sorted(range(len(vals)),key=lambda j:-vals[j])
        if vals[order[0]]>=.70 and vals[order[0]]-vals[order[1]]>=.20:refs[norm(r['noun'])]['CoDa']=COLORS[order[0]]
    hist=read(OUT/'history.json')
    for r in lines(ROOT/hist['parents']['human']['folder']/'questions.jsonl'):
        for v in r['refs']:
            if v.get('uncertain') or v.get('scope') or v['label'] not in COLORS:continue
            if v['source']=='memory' or (v['agreement'] or 0)>=70:refs[norm(v['name'])][v['source']]=v['label']
    words=defaultdict(set)
    for off,(lem,*_) in syn.items():
        for x in lem:words[norm(x)].add(off)
    good=defaultdict(Counter);imgs=defaultdict(Counter);unknown=defaultdict(list);delta=Counter()
    for r in gz('local-image-labels.jsonl.gz'):
        uid=r['uniqueID'];raw=r['nameability_label1'];count=r['nameability_N-ratings']
        if raw.strip().lower() in ('','nan','na','n/a'):continue
        terms=[norm(x) for x in raw.split(',') if x.strip()];m=int(float(count))
        if len(terms)!=m:unknown[uid].append(m);delta[len(terms)-m]+=1
        else:good[uid].update(terms);imgs[uid].update(set(terms))
    panels={'unparsed_votes':{},'unlimited_naming':{}}
    for r in data:
        uid=r['case_id'];w=r['name'];off=idx.get(r['synset']);parent=r['parent']
        if not parent or not off or wordids[w]>1 or CUES.intersection(w.split()):continue
        potential={norm(n) for n in syn[off][0] if len(words[norm(n)])==1 and not wordids.get(norm(n)) and not CUES.intersection(norm(n).split()) and not variant(w,norm(n))}
        missing=unknown[uid];votes=sum(missing);den=good[uid].total()+votes
        def possible(n):
            return den and good[uid][n]+votes>=max(5,.10*den) and imgs[uid][n]+len(missing)>=3
        for tag,pool in panels.items():
            candidates=potential if tag=='unlimited_naming' else {n for n in potential if possible(n) and possible(w)}
            if not candidates:continue
            colors=defaultdict(set)
            for n in {w,*candidates}:
                for source,col in refs[n].items():colors[col].add(source)
            if colors:pool[uid]=dict(parent=parent,colors={k:sorted(v) for k,v in colors.items()})
    counts={}
    for tag,pool in panels.items():
        counts[tag]={}
        for min_sources in (1,2):
            groups=defaultdict(list)
            for uid,r in pool.items():
                cc={c for c,n in r['colors'].items() if len(n)>=min_sources}
                if cc:groups[r['parent']].append((uid,cc))
            pairs={parent:sorted((a,b) for (a,x),(b,y) in combinations(rows,2) if any(c!=d for c in x for d in y)) for parent,rows in groups.items()}
            counts[tag][str(min_sources)]=dict(endpoints=sum(map(len,groups.values())),parents=sum(bool(x) for x in pairs.values()),possible={k:v for k,v in pairs.items() if v})
    save(OUT/'sensitivity.json',dict(mismatches=delta,unparsed_images=sum(len(v) for v in unknown.values()),bounds=counts,
        note='Each malformed image can allocate all its votes to every individually tested synonym. Unlimited naming also waives the cross-image/frequency gates. Conflicting candidate source labels may help either endpoint. These are optimistic upper bounds, not new usable pairs.'))
    print({k:{n:(x['endpoints'],x['parents']) for n,x in u.items()} for k,u in counts.items()})
if __name__=='__main__':check()
