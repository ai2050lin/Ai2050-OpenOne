"""P4469. Development re-pairing after P4467. Use only the existing two natural fields."""
from collections import Counter
import json, itertools, networkx as nx
from p4467_shared import (np,BASE as OLD,m,r,need,parent,Path,HERE,src,host,save,read,check_write,file_sha,
    validate_plan,digest,f64,HUES,execute,b,nat)
BASE=OLD.parent/'p4469'
ROOT=BASE/'pairs';D=ROOT/'local';PF=ROOT/'preflight.json'
INPUTS=[r.D,nat.D]
REF=['508835c14a31db3e25c39a9cc217fe6a66803dbc3fdf4d4cac900cf1b6d1910b',
     '77bde8d58b3c6e4291ecfff56fb9d33f5110366d3f0b37905670bde0a8a17bf0']
RULE=('Known exposed USDA plants only. Form three separate development panels, each disjoint internally: '
 'different flower, same flower, different congeneric flower (supplement only, remove duplicate unordered '
 'species edges from supplemental). Do NOT score the combined fruit/seed label. Maximum cardinality '
 'matching of equal token length, equal positions, mask, frame, order and all non-name IDs, with >=1/4 '
 'both first + closed word correct vs USDA on one name type. Maximize total eligible frame-order cells '
 'then favor same genus and disjoint name tokens, deterministic tie hash. Keep four cells for that '
 'name type even when wrong. Report counts, repeated species, family and alias limitations. '
 '>=20 disjoint different pairs and >=8 same for a local mechanistic stress test, no claim of '
 'verified biology, unseen species, independent families or capacity. 1GiB, CPU only.')
def data():
    q=m.ident();rows=[]
    for folder,ref in zip(INPUTS,REF):
        need(file_sha(folder/'index.json')==ref,'natural hash')
        x=read(folder/'questions.json')
        need(all(x[k]==v for k,v in q.items()),'model')
        observed=[json.loads(l) for l in (folder/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
        seen=Counter()
        for v,o in zip(x['cases'],observed,strict=True):
            t=v['stage'];j=seen[t];seen[t]+=1
            need(v['case_id']==o['case_id'] and o['ref']==HUES[v['gold']],'table')
            if v['field']=='flower':
                rows.append(dict(**v,srcid=REF.index(ref),rawindex=j,
                    strict=bool(o['match'] and o['first_match'] and not o['tie'] and o['closed'])))
    need(len(rows)==1536 and len(set(x['case_id'] for x in rows))==1536,'pool')
    return dict(**q,cases=rows)
def prior():
    r.verify_inputs()
    for d in INPUTS:
        need(src.inventory(d)==read(d/'index.json')['files'],'natural inventory')
        need(all(read(d/'conclusion.json')[key]['gate']['passed'] for key in ['main','pilot']),'gate')
def design():
    q=data();s=dict(parents=REF,nx=nx.__version__)
    p=m.base_plan(__file__,[Path(b.__file__),Path(r.__file__),Path(nat.__file__)],
        'P4469 等长物名新配对与同属、同色保护材料核验','排除前文长度和位置偏差。',
        '已测植物中可找到足够多等位异色和同色对作开发。','图匹配，按物种而非问题计数。',
        '标签歧义、名称重叠、先看过自然答案。',RULE,'p4469-pairs',1536,q,s,
        dict(layers=[0],readouts=['noun','answer'],targets=[],boundary='Existing token IDs, answers only.'),s)
    p['acquisition'].update(precision='CPU existing USDA flower and natural Qwen responses')
    validate_plan(p)
    return p,q,s
def aligned(a,b):
    if a['spans']!=b['spans'] or a['pos']!=b['pos'] or len(a['ids'])!=len(b['ids']):return False
    diff={k for k,(x,y) in enumerate(zip(a['ids'],b['ids'])) if x!=y}
    return bool(diff) and diff.issubset(a['spans']['N'])
def match(q):
    groups={}
    for i,v in enumerate(q['cases']):
        groups.setdefault(v['symbol'],{}).setdefault(v['name'],[]).append(i)
    allrows=q['cases'];edges={k:nx.Graph() for k in ['different','same','genus']}
    for x,y in itertools.combinations(sorted(groups),2):
        for name in ['common','scientific']:
            I,J=groups[x][name],groups[y][name]
            A,B=allrows[I[0]],allrows[J[0]]
            if not aligned(A,B):continue
            ok=[]
            for i,j in zip(I,J,strict=True):
                a,d=allrows[i],allrows[j]
                need(aligned(a,d) and (a['form'],a['order'])==(d['form'],d['order']),'equality')
                ok.append(a['strict'] and d['strict'])
            if not sum(ok):continue
            def toks(a):return {a['ids'][k] for k in a['spans']['N']}
            disjoint=toks(A).isdisjoint(toks(B));gen=A['genus']==B['genus']
            tag='different' if A['gold']!=B['gold'] else 'same'
            w=(sum(ok)*1000000+int(gen)*10000+int(disjoint)*100)*10**9+int(digest([4469,x,y,name])[:7],16)
            item=dict(x=x,y=y,I=I,J=J,name=name,genus=gen,disjoint=disjoint,eligible=ok,colors=[HUES[A['gold']],HUES[B['gold']]],
                      nouns=[A['noun'],B['noun']],families=[A['family'],B['family']])
            for k in ([tag,'genus'] if tag=='different' and gen else [tag]):
                g=edges[k]
                if not g.has_edge(x,y) or g[x][y]['weight']<w:g.add_edge(x,y,weight=w,item=item)
    pairs=[];seen=set()
    for k,g in edges.items():
        order=sorted(sorted(e) for e in nx.max_weight_matching(g,maxcardinality=True))
        for u,v in order:
            if (u,v) in seen:continue
            seen.add((u,v))
            pairs.append(dict(panel=k,**g[u][v]['item']))
    return pairs
def run(q,s):save(D/'pairs.json',match(q))
def score(q,s,first):
    pairs=read(D/'pairs.json')
    if not first:need(pairs==match(q),'matching')
    rep={};tab=[]
    for tag in ['different','same','genus']:
        subset=[z for z in pairs if z['panel']==tag]
        need(len({a for z in subset for a in [z['x'],z['y']]})==len(subset)*2,'repeated')
        rep[tag]=dict(pairs=len(subset),congeneric=sum(z['genus'] for z in subset),
          strict=sum(sum(z['eligible']) for z in subset),allfour=sum(all(z['eligible']) for z in subset),
          families=len({a for z in subset for a in z['families']}),disjoint=sum(z['disjoint'] for z in subset))
    for z in pairs:
        for i,j,ok in zip(z['I'],z['J'],z['eligible']):
            a,c=q['cases'][i],q['cases'][j]
            need(aligned(a,c),'pair')
            tab.append(dict(panel=z['panel'],case_id=a['case_id'],other=c['case_id'],strict=ok,
                n=len(a['ids']),noun=a['noun'],other_noun=c['noun'],genus=z['genus']))
    rep.update(total_pairs=len(pairs),unique_species=len({a for z in pairs for a in [z['x'],z['y']]}),
        passed=rep['different']['pairs']>=20 and rep['same']['pairs']>=8)
    return rep,tab,pairs
if __name__=='__main__':
    check_write(BASE,2**30)
    BASE.mkdir(exist_ok=True)
    execute(src.arguments(),ROOT,design,run,score,prior)
