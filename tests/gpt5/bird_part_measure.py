"""Measure identity, part, visibility and training-only selection against official held images."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import gzip
import html
import json
import re
import sys
import numpy as np
import networkx as nx
from bird_part_material import OUT,ROOT,PARTS,MD5,ENTRY,read,save,file_sha,digest,checked_dir
from bird_part_sources import META
from real_object_color_material import COLORS
from fruit_history_match import exact_power

N=11788
CUES=set('gray grey black blue brown green orange pink purple red white yellow buff rufous chestnut indigo scarlet golden gold silver ivory rusty rose rosy vermilion vermillion copper bronze cerulean azure violet cinnamon tawny ochre olivaceous olive wine bay cobalt slate sooty coal dusky glossy dark light pallid pale painted pied tricolored tricoloured bicolored bicoloured multicolored'.split())
def normalize(name):return re.sub('[^a-z]','',name.casefold())
def dictionary(fname,folder=META):
    out={}
    for line in (folder/fname).read_text(encoding='utf8').splitlines():
        key,value=line.strip().split(maxsplit=1);assert int(key) not in out;out[int(key)]=value.strip()
    return out

def species():
    page=(META/'usgs-bbl.html').read_text(encoding='utf8',errors='replace')
    names=defaultdict(set)
    for text in re.findall(r'<tr\b[^>]*>(.*?)</tr>',page,re.I|re.S):
        cells=[html.unescape(re.sub('<[^>]+>','',c)).strip() for c in re.findall(r'<td\b[^>]*>(.*?)</td>',text,re.I|re.S)]
        if len(cells)>=6 and re.fullmatch('[A-Z][a-z]+ [a-z]+',cells[5]):names[normalize(cells[2])].add(cells[5])
    assert len(names)>500
    oldfile=ROOT/'tests/gpt5/result/real_object_color_atlas_v1/model-objects.jsonl'
    assert file_sha(oldfile)==read(OUT/'protocol.json')['analysis']['selection']['previous_names']
    old={normalize(json.loads(line)['noun']) for line in oldfile.read_text(encoding='utf8').splitlines()}
    seen={};scientific=Counter();records=[]
    for idx,raw in dictionary('classes.txt').items():
        common=raw.partition('.')[2].replace('_',' ');key=normalize(common)
        other=names.get(key,set());taxon=next(iter(other)) if len(other)==1 else None
        cues=sorted(w for w in re.findall('[a-z]+',common.lower()) if w in CUES or any(w.startswith(c) and len(w)>len(c) and w[len(c):] in ('ish','ishness','ed','colored','coloured','ly') for c in CUES))
        r=dict(id=idx,name=common,taxon=taxon,genus=taxon.split()[0] if taxon else None,colour_cues=cues,prior_exact=key in old,raw_name=raw);records.append(r)
        if taxon:scientific[taxon]+=1
    for r in records:r['reasons']=[a for a,v in [('ambiguous or missing exact species name',not r['taxon']),('colour word in name',r['colour_cues']),('previously prompted name',r['prior_exact']),('duplicate taxon',scientific[r['taxon']]>1)] if v]
    assert len(records)==200;return records

def make_arrays():
    mapping=next((f for f in (META/'attributes/attributes.txt',META/'attributes.txt') if f.exists()),None)
    if mapping is None:raise ValueError('missing original attribute name dictionary')
    at=dictionary(mapping.name,mapping.parent);parts=dictionary('parts/parts.txt')
    assert len(at)==312 and set(PARTS)<=set(parts.values())
    iattr={};partmap={};color_names=defaultdict(dict)
    for k,name in at.items():
        for j,part in enumerate(PARTS):
            pre=f'has_{part}_color::'
            if name.startswith(pre):
                suffix=name[len(pre):];color_names[j][suffix]=k;iattr[k]=(j,suffix)
    assert all(len(color_names[j])>=11 for j in range(len(PARTS)))
    visible=np.zeros((N+1,len(PARTS)),bool);vis_seen=np.zeros((N+1,15),bool)
    for line in (META/'parts/part_locs.txt').read_text().splitlines():
        i,k,x,y,v=line.split();i=int(i);k=int(k);assert 1<=i<=N and not vis_seen[i,k-1];vis_seen[i,k-1]=True
        if parts[k] in PARTS:visible[i,PARTS.index(parts[k])]=int(v)==1
    assert vis_seen[1:].all()
    positives=np.zeros((N+1,len(PARTS),len(COLORS)+1),bool)
    seen=np.zeros((N+1,312),bool);certs=Counter()
    with (META/'attributes/image_attribute_labels.txt').open('rb') as src:
        for line in src:
            a=line.split()
            if not a:continue
            i,k,p,c=map(int,a[:4]);assert 1<=i<=N and 1<=k<=312 and not seen[i,k-1] and p in (0,1) and c in (1,2,3,4)
            seen[i,k-1]=True;certs[c]+=1
            if k in iattr and p and c>=3:
                j,col=iattr[k];col='gray' if col=='grey' else col
                positives[i,j,COLORS.index(col) if col in COLORS else -1]=True
    assert seen[1:].all()
    split=np.array([False]+[bool(int(v)) for _,v in sorted(dictionary('train_test_split.txt').items())])
    ids=np.array([0]+[int(v) for _,v in sorted(dictionary('image_class_labels.txt').items())])
    photos=dictionary('images.txt');assert len(photos)==N and len(set(photos.values()))==N and len(split)==len(ids)==N+1
    n=positives[:,:,:-1].sum(2);approved=visible&~positives[:,:,-1]&(n>=1)
    strict=np.where(approved&(n==1),positives[:,:,:-1].argmax(2),-1)
    weight=positives[:,:,:-1]/np.maximum(n,1)[:,:,None]*approved[:,:,None]
    return visible,positives,strict,weight,split,ids,photos,dict(certainty=certs,attributes=len(at),original_colour_names=sorted(color_names[0]))

def marginal(idx,w):
    d=w[idx].sum(0);count=d.sum(1);labels=d.argmax(1);ordered=np.sort(d,axis=1)
    valid=(count>=10-1e-8)&(ordered[:,-1]>=.65*count)&((ordered[:,-1]-ordered[:,-2])>=.25*count)
    return d,labels,valid

def paired(i,j,a,b,idx,strict):
    s=strict[idx];valid=(s[:,i]>=0)&(s[:,j]>=0);both=(s[:,i]==a)&(s[:,j]==b)&valid
    return dict(n=int(valid.sum()),hits=int(both.sum()),rate=float(both.sum()/valid.sum()) if valid.any() else 0,
        examples=idx[both][:3].tolist(),counter=idx[valid&~both][:3].tolist())

def select(birds,strict,w,idxset,labels):
    per=defaultdict(list);options=defaultdict(list)
    for r in birds:
        sid=r['id'];idx=np.flatnonzero(idxset&(labels==sid));_,col,valid=marginal(idx,w)
        for i,j in combinations(range(len(PARTS)),2):
            a,b=int(col[i]),int(col[j])
            if not(valid[i] and valid[j]) or a==b:continue
            v=paired(i,j,a,b,idx,strict)
            if v['n']<8 or v['rate']<.60:continue
            p=dict(sid=sid,genus=r['genus'],name=r['name'],parts=[i,j],colors=[a,b],train=v)
            if r['reasons']:continue
            per[r['genus']].append(p);options[i,j].append(p)
    priority=lambda p:(-p['train']['rate'],-p['train']['n'],digest([3155,p['sid'],p['parts']]))
    singles=[min(ps,key=priority) for g,ps in sorted(per.items())]
    edges={};n_edges=0
    for pair,ps in sorted(options.items()):
        for a,b in combinations(ps,2):
            if a['genus']==b['genus'] or any(x==y for x,y in zip(a['colors'],b['colors'])):continue
            n_edges+=1;gg=tuple(sorted([a['genus'],b['genus']]));rev=a['colors']==b['colors'][::-1]
            score=(rev,min(a['train']['rate'],b['train']['rate']),min(a['train']['n'],b['train']['n']),digest([3155,a['sid'],b['sid'],pair]))
            if gg not in edges or score>edges[gg][0]:edges[gg]=score,(a,b)
    graph=nx.Graph();graph.add_nodes_from(sorted(per))
    for (g,h),(score,_) in sorted(edges.items()):
        graph.add_edge(g,h,weight=int(score[0])*10**13+round(score[1]*1000)*10**8+score[2]*10**5+int(score[3][:5],16)%100000)
    match=nx.max_weight_matching(graph,maxcardinality=True)
    rectangles=[edges[p][1] for p in sorted(tuple(sorted(t)) for t in match)]
    return dict(singles=singles,rectangles=rectangles,number_candidates=sum(map(len,per.values())),pairs=n_edges,genus_edges=len(edges))

def evaluate(panel,strict,w,split,species):
    summary={}
    for s in [*panel['singles'],*(r for edge in panel['rectangles'] for r in edge)]:
        k=str(s['sid'])+'/'+'-'.join(map(str,s['parts']))
        if k in summary:continue
        sid=s['sid'];p=s['parts'];colors=s['colors'];held=np.flatnonzero((~split)&(species==sid));check=paired(*p,*colors,held,strict)
        joint=held[(strict[held,p[0]]>=0)&(strict[held,p[1]]>=0)]
        train=np.flatnonzero(split&(species==sid));other=np.flatnonzero(split&(species!=sid)&(species>0))
        xy=w[train].sum(0);background=w[other].sum(0)
        base_preds=dict(global_=np.repeat(background.sum(0).argmax(),2),species=np.repeat(xy.sum(0).argmax(),2),part=background[p].argmax(1),both=np.array(colors))
        rates={b:[float((strict[joint,ps]==val).mean()) if len(joint) else None for ps,val in zip(p,pred)] for b,pred in base_preds.items()}
        summary[k]=dict(**s,hold=check,passes=check['n']>=8 and check['rate']>=.60,baselines=rates)
    lookup=lambda r:summary[str(r['sid'])+'/'+'-'.join(map(str,r['parts']))]
    groups={'singles':[[lookup(r)] for r in panel['singles']],'rectangles':[[lookup(r) for r in edge] for edge in panel['rectangles']]}
    total={}
    for k,rs in groups.items():
        n=len(rs);good=sum(all(r['passes'] for r in group) for group in rs)
        values={b:[np.mean([r['baselines'][b][j] for r in group for j in (0,1)]) for group in rs if all(r['hold']['n']>0 for r in group)] for b in ['global_','species','part','both']}
        total[k]=dict(frozen=n,confirmed=good,ready=good>=48 and good>=.8*n,scored_groups=len(values['both']),baselines={b:float(np.mean(va)) if va else None for b,va in values.items()})
    return summary,total

def run():
    checked_dir(OUT,400*2**20,operation='逐图部位联合核验')
    assert read(OUT/'registration.json')['state']=='running' and file_sha(ENTRY)==read(OUT/'protocol.json')['entrypoint_sha256']
    assert read(OUT/'source-release.json')['md5']==MD5 and all(file_sha(META/f)==v for f,v in read(OUT/'annotation-hashes.json').items())
    assert file_sha(META/'usgs-bbl.html')==read(OUT/'taxonomy-source.json')['sha']
    save(OUT/'measurement-version.json',dict(code=file_sha(Path(__file__)),labels_unscored=True))
    birds=species();vis,pos,strict,w,split,sids,photos,info=make_arrays()
    s=select(birds,strict,w,split,sids);save(OUT/'train-selected.json',s)
    checked,summary=evaluate(read(OUT/'train-selected.json'),strict,w,split,sids)
    save(OUT/'held-check.json',checked);save(OUT/'birds.json',birds)
    with gzip.open(OUT/'case_results.jsonl.gz','wt',encoding='utf8') as f:
        for i in range(1,N+1):
            d=dict(id=i,photo=photos[i],sid=int(sids[i]),split='train' if split[i] else 'test',parts=[dict(part=p,visible=bool(vis[i,j]),positive=[(COLORS+['unmapped'])[c] for c in np.flatnonzero(pos[i,j])],strict=COLORS[strict[i,j]] if strict[i,j]>=0 else None) for j,p in enumerate(PARTS)])
            f.write(json.dumps(d,separators=(',',':'))+'\n')
    excluded=Counter(a for b in birds for a in b['reasons'])
    rep=dict(run=read(OUT/'registration.json')['id'],state='completed',images=N,species=len(birds),training=int(split.sum()),held=int(N-split.sum()),parts=PARTS,source=info,
        exact_taxa=sum(bool(b['taxon']) for b in birds),cue_and_exposure_free=sum(not b['reasons'] for b in birds),exclusion=excluded,
        unique_genera=len({b['genus'] for b in birds if not b['reasons']}),visible={p:int(vis[:,i].sum()) for i,p in enumerate(PARTS)},joint_eligible_unique={p:int((strict[:,i]>=0).sum()) for i,p in enumerate(PARTS)},
        multicolour=int((vis & (pos[:,:,:-1].sum(2)>1)).sum()),unmapped=int((vis&pos[:,:,-1]).sum()),potential=s['number_candidates'],raw_crosses=s['pairs'],genus_edges=s['genus_edges'],freeze_sha=file_sha(OUT/'train-selected.json'),
        capacity=summary,nominal_sign_power=exact_power(24,.8),model_forwards=0)
    save(OUT/'conclusion.json',rep);print(json.dumps(rep),flush=True)
if __name__=='__main__':run()
