"""Count complete, token-matched botanical name crosses before querying any model."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from urllib.parse import urlencode
import csv
import gzip
import hashlib
import json
import re
import sys
import numpy as np
from wordfreq import zipf_frequency
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from flower_population_panel import OUT as OLD,REF,USDA,CUE,read,rows,save,file_sha,digest,COLORS,checked_dir
from flag_corner_material import exact_power,write_lines,Client,validate_plan,runtime_identity
from flower_species_pair import B
OUT=OLD.parent/'flower_name_rectangles_v1';MAT=OUT/'material'
ENTRY=ROOT/'tests/gpt5/flower_rectangle_material.py';METHOD='flower-real-binomial-rectangle-capacity.v1';GPU_METHOD='flower-real-binomial-rectangle.v1'
STAGES=('discovery','confirm','reserve')
RULE=dict(universe='All standardized binomials in the exact public flower-references archive. Exclude missing/discordant hues, irregular or hybrid names, previous four organ/name panels and all genera of every prepared Phase 3149 model question including withheld. Preserve raw labels and exclusions; discordant or missing items never scored. Exclude USDA documented synonym-only binomial, ambiguous accepted IDs or genus/epithet with common Latin colour prefix. USDA absence stays flagged. Cross-database agreement is not proof of source independence. English wordfreq used as a familiarity proxy, not model exposure.',
 enumeration='Among remaining singly labelled identities retain epithets present in 2..150 different eligible genera, and up to 64 per genus ranked by cross-genus availability then ASCII spelling. Enumerate all choose(2) epithet pairs within these genus lists and all genus pairs in their intersection, each rectangle counted once. Strict: both genera tokenize to same length preceded by space and both epithets likewise under the frozen tokenizer; both component frequency proxies within 1.5 Zipf. Design covers exact shared spellings, excluding grammatical gender variants. Report exclusions, structural capacity before matching and strict count; record an exact compact per-epithet-pair inventory. Two names sharing spelling do not imply semantic identity.',
 sampling='For strict rectangles compute physical truth shape (flat, genus, epithet, diagonal, mixed), source support and independent genus directions (largest colour count after removing the two tested epithets in each genus; >=3 donors per genus, top frequency lead >=.15 and different dominant colours). Retain up to 32 lowest hash candidates per (genus, informative status, physical shape) as search pool, count full eligible inventory separately. Find a feasible disjoint packing by 32 deterministic greedy passes, no repeated genus or epithet anywhere. Aim for about 3/4 informative; cycle physical truth types including flat; report attained mix. Select best packing by attainable stages, then number of directed contrasts and total families, never model outputs. This gives a constructive lower bound, not an exact maximum packing.',
 capacity='Use 3 whole stages when >=48 disjoint rectangles and >=36 informative, otherwise two. Up to 24 per stage, informative and other shapes interleaved across splits. Behaviour can run if >=16 disjoint families per discovery and confirm. Directional prior claims require >=12 informative in each stage; physical specificity uses >=8 varied truth patterns per assessed stage. If only two stages are available no causal confirmation with reused samples. Report exact one-sided .025 sign-test power at .80 and .90 independent direction rate. No post-hoc relaxation.',
 controls='For a frozen model panel, external donor species exclude all selected names. Global frequency, genus distribution, and exact epithet outside both focal genera, plus fixed white/yellow and row or column swaps are distinct. Store donor counts, source-grade quality, genus/epithet token lengths and frequency. Use separate naming-preference vs physical-truth gates. Natural documents are retrospective; model prompts are unopened.')

def register(token):
    checked_dir(MAT,400*2**20,operation='登记实存植物双名四格的材料容量')
    c=Client(token_file=token);h=read(OUT/'history.json')
    ack=c.request('/runs/'+h['parent']+'/receipt?verify=true');assert ack['receipt_sha256']==h['receipt'] and not ack['missing_core_roles']
    src=read(OLD/'history.json');p=src['parents'][0];a=c.request('/runs/'+p['id']+'/receipt?verify=true')
    assert a['receipt_sha256']==p['receipt'] and file_sha(REF)==src['reference']['sha256']==next(q['sha256'] for q in a['artifacts'] if q['name']==REF.name)
    checks={}
    for method in (METHOD,GPU_METHOD):checks[method]=c.request('/runs?'+urlencode(dict(method=method,limit=5)))['total']
    assert not any(checks.values());save(MAT/'history.json',dict(prior=h,reference=p,exact=checks))
    hashes={str(f.relative_to(ROOT)):file_sha(f) for f in (REF,OLD/'material.json',OLD/'panel.json',USDA/'plantlst.txt')}
    code=file_sha(ENTRY);srcsha=digest(hashes)
    with gzip.open(REF,'rt',encoding='utf8') as src,(MAT/'questions.jsonl.gz').open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as dest:
        for line in src:
            name=json.loads(line)[0];dest.write((json.dumps(dict(case_id=name,question='eligibility for complete four-binomial crosses'),separators=(',',':'))+'\n').encode())
    plan=dict(schema='research_test_plan.v1',kind='real',title='真实植物学名四格：属名与种加词互换的独立材料容量',objective='能否在没有做过模型题的新属中选出四个真实双名，隔离属名、种加词与组合？',hypothesis='真实物种的命名关系包含足够多互不重叠且等长的完整四格。',principle=RULE['enumeration'],alternatives='许多种加词仅见于一个属，连通四格可能重复属或同义名；有交叉结构也可能缺真实色差或独立先验。',criteria=RULE['capacity'],domains=['KN'],family_ids=['plant-species-color','real-binomial-cross'],entrypoint_sha256=code,
        dataset=dict(id='botanical-rectangle-material',revision='1',case_count=269720,content_sha256=srcsha,split_manifest_sha256=digest(RULE),exposure='Published physical labels already used; all new model prompts unopened.'),
        acquisition=dict(model_id='External botanical observations (CPU)',model_snapshot=srcsha,tokenizer_sha256=read(OLD/'plan.json')['acquisition']['tokenizer_sha256'],inputs_sha256=srcsha,code_sha256=code,environment_sha256=digest(runtime_identity()),precision='recorded colour labels, exact counts',seed=3150,generation=dict(model_forward=False),capture=dict(layers=['external name graph'],readouts=['complete 4-cycles'],boundary='Published identity and flower-colour measurements only.')),
        analysis=dict(method_version=METHOD,selection=RULE|dict(files=hashes),code_sha256=code,scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);pf=c.preflight(plan);save(MAT/'protocol.json',plan);save(MAT/'preflight.json',pf)
    reg=c.start(pf,'flower-rectangle-reference-'+digest(plan)[:18],'new_acquisition','首次对标准学名图的完整四格数、等长约束、独立属与种加词容量进行可复算审计。');save(MAT/'registration.json',reg);print(reg['id'],flush=True)

def key(*args):return hashlib.blake2s('|'.join(map(str,args)).encode(),digest_size=8).hexdigest()
def shape(c):
    a,b,x,y=c
    if len(set(c))==1:return 'flat'
    if a==b and x==y:return 'genus'
    if a==x and b==y:return 'epithet'
    if a==y and b==x:return 'diagonal'
    return 'mixed'
def pack(candidates):
    def quality(sel):
        n=len(sel);i=sum(r[4] for r in sel)
        return (int(n>=48 and i>=36),min(48,i),min(72,n),len({r[5] for r in sel}),n)
    best=[]
    for seed in range(32):
        queues=defaultdict(list)
        for c in candidates:queues[c[4],c[5]].append(c)
        for a in queues.values():a.sort(key=lambda c:key('packing',seed,*c[:4]),reverse=True)
        used=set();selected=[];categories=sorted(queues);step=0
        while any(queues.values()):
            informative=(step%4)!=3;names=('genus','epithet','diagonal','mixed','flat')
            wanted=names[(step//4+step%4)%5];levels=sorted(categories,key=lambda k:(k[0]!=informative,k[1]!=wanted,key(seed,step,k)))
            chosen=None
            for level in levels:
                pending=queues[level]
                while pending:
                    c=pending.pop()
                    if used.isdisjoint(c[:4]):chosen=c;break
                if chosen:break
            if not chosen:break
            selected.append(chosen);used.update(chosen[:4]);step+=1
        if quality(selected)>quality(best):best=selected
    return best

def run():
    from transformers import AutoTokenizer
    from heapq import nsmallest
    checked_dir(MAT,400*2**20,operation='枚举真实植物双名四格')
    plan=read(MAT/'protocol.json');reg=read(MAT/'registration.json');assert reg['state']=='running' and file_sha(ENTRY)==plan['entrypoint_sha256']
    assert all(file_sha(ROOT/n)==v for n,v in plan['analysis']['selection']['files'].items())
    old=set(read(OLD/'material.json')['old_genera'])|{r['genus'] for r in read(OLD/'panel.json')};accepted=defaultdict(set);syn=set()
    with (USDA/'plantlst.txt').open(encoding='cp1252',errors='replace',newline='') as src:
        for row in csv.DictReader(src):
            full=row['Scientific Name with Author'];match=re.match(r'^([A-Z][a-z]+ [a-z][a-z-]+)(?:\s|$)',full)
            if not match or re.search(r'\b(?:var\.|ssp\.|subsp\.|forma\b)| ×| x ',full):continue
            if row['Synonym Symbol']:syn.add(match[1])
            else:accepted[match[1]].add(row['Symbol'])
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True);by_g=defaultdict(set);by_e=defaultdict(set);data={};exclude=Counter();freq={};length={};genstats=defaultdict(Counter)
    with gzip.open(REF,'rt',encoding='utf8') as src,gzip.open(MAT/'source-crosswalk.jsonl.gz','wt',encoding='utf8') as dest:
        for line in src:
            n,g,_,refs,grade,col=json.loads(line);ep=n.split()[-1]
            if not col:reason=grade
            elif g in old:reason='old or reserved genus'
            elif not re.fullmatch('[A-Z][a-z]+ [a-z][a-z-]+',n):reason='irregular name'
            elif any(CUE.match(t.lower()) for t in n.split()):reason='Latin colour cue'
            elif n in syn and not accepted.get(n):reason='USDA synonym only'
            elif len(accepted.get(n,()))>1:reason='USDA homonym'
            else:reason='eligible'
            exclude[reason]+=1;dest.write(json.dumps([n,reason,refs],separators=(',',':'))+'\n')
            if reason!='eligible':continue
            r=dict(name=n,genus=g,epithet=ep,grade=grade,refs=refs,color=col,usda=sorted(accepted.get(n,())))
            data[g,ep]=r;by_g[g].add(ep);by_e[ep].add(g);genstats[g][col]+=1
    print('source crosswalk',exclude,'eligible',len(data),flush=True)
    words=sorted(set(by_g)|set(by_e));freq={t:zipf_frequency(t,'en') for t in words}
    ids=tok([' '+t for t in words],add_special_tokens=False,verbose=False).input_ids;length={t:len(q) for t,q in zip(words,ids)}
    inverted=defaultdict(list)
    for g,es in by_g.items():
        select=sorted([e for e in es if 2<=len(by_e[e])<=150],key=lambda e:(-len(by_e[e]),e))[:64]
        for e,f in combinations(sorted(select),2):inverted[e,f].append(g)
    inventory=Counter();buckets=defaultdict(list);nrows=0
    with gzip.open(MAT/'epithet-pairs.jsonl.gz','wt',encoding='utf8') as output:
        for (e,f),gs in sorted(inverted.items()):
            if len(gs)<2:continue
            gs.sort();size=len(gs)*(len(gs)-1)//2;inventory['structural']+=size;counts=Counter()
            if length[e]==length[f] and abs(freq[e]-freq[f])<=1.5:
                stats={}
                for g in gs:
                    hist=genstats[g].copy();hist[data[g,e]['color']]-=1;hist[data[g,f]['color']]-=1;v=sorted(((n,c) for c,n in hist.items()),reverse=True);n=sum(hist.values())
                    stats[g]=(v[0][1],n>=3 and (v[0][0]-(v[1][0] if len(v)>1 else 0))>=.15*n)
                for g,h in combinations(gs,2):
                    if length[g]!=length[h] or abs(freq[g]-freq[h])>1.5:continue
                    cells=[data[a,b] for a in (g,h) for b in (e,f)];sc=shape([r['color'] for r in cells])
                    directed=bool(stats[g][1] and stats[h][1] and stats[g][0]!=stats[h][0]);t=(g,h,e,f,directed,sc)
                    counts[sc]+=1;inventory['strict']+=1;inventory['informative']+=int(directed);inventory['all_corroborated']+=all(r['grade']=='corroborated' for r in cells)
                    for genus in (g,h):
                        bucket=buckets[genus,directed,sc];bucket.append((key('candidate',*t[:4]),t))
                        if len(bucket)>=64:bucket[:]=nsmallest(32,bucket)
            output.write(json.dumps([e,f,gs,size,dict(counts)],separators=(',',':'))+'\n');nrows+=1
            if nrows%4000==0:print('counted epithet-pair families',nrows,'of at most',len(inverted),'strict',inventory['strict'],flush=True)
    candidates=sorted({t for bucket in buckets.values() for _,t in nsmallest(32,bucket)})
    selected=pack(candidates);info=[r for r in selected if r[4]];others=[r for r in selected if not r[4]]
    k=3 if len(selected)>=48 and len(info)>=36 else 2;per=min(24,len(selected)//k);slots=k*per
    info_n=min(len(info),max(k*12,slots*3//4,slots-len(others)),slots);other_n=slots-info_n
    # One cyclic assignment shared by both queues keeps all stage sizes identical.
    selected=info[:info_n]+others[:other_n];assert len(selected)==slots
    targets={(a,b) for g,h,e,f,*_ in selected for a in (g,h) for b in (e,f)}
    gc=defaultdict(Counter);ec=defaultdict(Counter);global_n=Counter()
    for (g,e),r in data.items():
        if (g,e) in targets:continue
        c=r['color'];gc[g][c]+=1;ec[e][c]+=1;global_n[c]+=1
    def vector(c):return np.array([c[x] for x in COLORS],dtype=float)
    prior=vector(global_n)+1;prior/=prior.sum()
    def prob(count):v=vector(count)+11*prior;return (v/v.sum()).tolist()
    panel=[];used=set()
    for i,(g,h,e,f,inf,sc) in enumerate(selected):
        assert used.isdisjoint((g,h,e,f));used.update((g,h,e,f))
        cells=[]
        for gi,a in enumerate((g,h)):
            for ei,b in enumerate((e,f)):
                r=data[a,b];cells.append(r|dict(i=gi,j=ei,g_tokens=length[a],e_tokens=length[b],g_zipf=freq[a],e_zipf=freq[b],g_count=dict(gc[a]),e_count=dict(ec[b]),distribution=dict(genus=prob(gc[a]),epithet=prob(ec[b]),global_prior=prior.tolist())))
        panel.append(dict(id='rect-'+key(g,h,e,f),stage=STAGES[i%k],informative=inf,truth_shape=sc,cells=cells))
    save(MAT/'panel.json',panel);write_lines(MAT/'case_results.jsonl',panel or [dict(missing='No disjoint quartets within frozen constraints')])
    stages={s:dict(n=len(v),informative=sum(r['informative'] for r in v),shape=Counter(r['truth_shape'] for r in v),grades=Counter(c['grade'] for r in v for c in r['cells'])) for s in STAGES[:k] for v in [[r for r in panel if r['stage']==s]]}
    rep=dict(run=reg['id'],state='completed',source_counts=exclude,old_genera=len(old),eligible_genera=len(by_g),eligible_epithets=len(by_e),reference_sha=file_sha(REF),inventory=inventory,candidate_pool=len(candidates),feasible_packing=len(info)+len(others),packing_informative=len(info),selected=len(panel),stage_capacity=stages,ready=per>=16,power={str(n):exact_power(n,.8) for n in {12,16,per}},power90={str(n):exact_power(n,.9) for n in {12,16,per}},panel_sha=digest(panel))
    save(MAT/'conclusion.json',rep);print(rep,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    else:run()
