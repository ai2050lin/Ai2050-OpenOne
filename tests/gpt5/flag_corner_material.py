"""Audit the UCI flag corner against a versioned flag rendering before any model trial."""
from collections import Counter,defaultdict
from functools import lru_cache
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import csv
import math
import re
import shutil
import sys
import unicodedata
import numpy as np
from PIL import Image
import networkx as nx
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from wordfreq import zipf_frequency
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_history_sources import read
from fruit_history_match import exact_power,rows
from real_object_color_material import write_lines,COLORS
from deploy.test_archive_client import Client,save,runtime_identity
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import file_sha,digest,validate_plan
from urllib.parse import urlencode

OUT=ROOT/'tests/gpt5/result/flag_corner_identity_v1'
MAT=OUT/'material';ENTRY=Path(__file__).resolve();METHOD='flag-upper-hoist-dual-source-capacity.v1'
GPU_METHOD='qwen14-flag-upper-hoist-unaided.v1'
STAGES=('discovery','confirm','reserve')
# Conservative only. Leave ambiguous historical entities and spelling errors unlinked.
ALIASES={'Antigua-Barbuda':'ag','British-Virgin-Isles':'vg','Cape-Verde-Islands':'cv','Faeroes':'fo',
    'Falklands-Malvinas':'fk','Ivory-Coast':'ci','Maldive-Islands':'mv','St-Kitts-Nevis':'kn','St-Lucia':'lc',
    'St-Vincent':'vc','Trinidad-Tobago':'tt','Turks-Cocos-Islands':'tc','UAE':'ae','UK':'gb','USA':'us',
    'US-Virgin-Isles':'vi','Vatican-City':'va'}
RULE=dict(source='All 194 UCI Flags rows (Collins 1986, deposited 1990), all 254 Flagpedia PNGs at native aspect ratio, package snapshot SHA. Use only UCI column 29 (1-based). No political, demographic, or second-corner prediction. Keep both original labels. Join exact normalized modern names or conservative listed aliases; unresolved obsolete/ambiguous names, duplicate identities and unmatched modern codes are explicit missingness.',
    pixel='Front rendering flat, hoist shown on viewer left, top-left pixel from upper hoist corner. Probe x/y normalized [0,.005,.01,.015,.02,.025,.03] each, round to nearest pixel. All 49 samples must be opaque and all basic names must agree. Separate transparency at local corner from nonrectangular flags. Independently map RGB to HSV with frozen hue bins. Historical gold = yellow; do not treat brown as orange (UCI merges them in certain columns). Archive raw RGB(A), coordinates and method. Agreement of two epochs at a corner does not establish an unchanged design. For known asymmetric front/reverse conventions or a textual emblem under the historical schema, exclude from test and retain observations. Names containing basic colour strings excluded, print version differences and chart orientation.',
    geometry='Sample PNG at centres of 32 by 32 cells; retain whole-layout raster. Distance is one minus maximum matching pixel fraction after a one-to-one permutation of palette labels, using Hungarian assignment, ignoring exact hue. Complete-link clusters at 0.20 maximum distance. Union clusters in the same partition if any two designs differ by at most .04; no near-identical design may straddle stages. Near geometry can hide small emblems. A strict pair is inside a complete-link cluster, different corner colours, region recorded, name familiarity (English wordfreq zipf) difference <=1.5. Maximize number of non-overlapping pairs, then prefer same region, geometrical proximity, smaller familiarity difference. No model outputs in material selection. Keep all entities (including unpaired).',
    capacity='Set aside entire design families. Evaluate disjoint 3-way and 2-way allocations, choose 3 only if each allows >=12 disjoint strict pairs, >=6 independent design groups for strict pairs, >=3 colours and >=24 identities. Otherwise use 2 groups; selection balances weakest strict capacity then identity support under 256 deterministic allocations. Name-only behaviour discovery can be measured if both partitions have >=24 identities, >=6 design groups, >=3 observed colours; if fewer than 12 pairs or 6 strict groups on either side, any narrow matched claim is underpowered and cannot trigger causal interventions. 12 pairs is a screen for large contrasts (report exact directional sign-test power at .8 and .9, one-sided alpha .025); report actual clusters and uncertainty, do not estimate population prevalence from a contrast-enriched subset.',
    model='Held prompts independent of discovery wordings; raw full-vocabulary top token and full greedy generation to EOS (or explicit truncation), no image/colour options in input. Frozen before any model forward. Preregister exact performance and comparison against six predictors (global, design, region, name frequency, spelling and paired alternative); gates exclude underpowered matched claims. No intervening if discovery and independent behavioural evidence do not pass. A separately untouched and adequate causal panel needed for candidate confirmation.')

def norm(s):return ''.join(c for c in unicodedata.normalize('NFKD',s.lower().replace('&','and')) if 'a'<=c<='z')
def source_rows():
    with ZipFile(OUT/'uci-flags.zip') as z:return list(csv.reader(z.read('flag.data').decode('ascii').splitlines()))
def register(token):
    checked_dir(MAT,100*2**20,operation='登记真实旗面部位的物理参照核验')
    c=Client(token_file=token);hist=read(OUT/'formal-search.json');sources=read(OUT/'sources.json')
    for n,v in sources.items():assert file_sha(OUT/n)==v['sha']
    for method in (METHOD,GPU_METHOD):
        found=c.request('/runs?'+urlencode({'method':method,'limit':25}));hist.append(dict(query=method,total=found['total'],hits=[v['id'] for v in found['items']]));assert not found['total']
    prior=read(OUT.parent/'within_class_color_v1/closeout.json');receipt=c.request('/runs/'+prior['run']+'/receipt?verify=true');assert receipt['receipt_sha256']==prior['receipt'] and receipt['readback_verified']
    save(MAT/'history.json',dict(search=hist,prior=prior['run'],receipt=prior['receipt'],increment='New standardized item and fixed part, historical label plus independent pixel readout. No flag in archived photo prompts supplies upper-corner observations.'))
    names=[dict(case_id=r[0],object=r[0],position='upper hoist corner in the reference drawing') for r in source_rows()];write_lines(MAT/'questions.jsonl',names)
    code=file_sha(ENTRY);data=digest(sources);qsha=file_sha(MAT/'questions.jsonl')
    plan=dict(schema='research_test_plan.v1',kind='real',title='真实旗帜左上角的跨年份颜色、像素与独立设计容量',objective='以旗杆在左的平展图样为准，哪一些实物身份能在两份不同年代的资料中确定同一角落的色名，并配成设计相近而异色的独立对照？',hypothesis='公开历史表与固定角上的现代原像素可支持一批身份清晰、图样相近而不同色的对照。',principle=RULE['pixel'],alternatives='旗面版本不同、历史名称歧义、色名折叠、透明轮廓和近亲设计可能使真实独立样本不足。',criteria=RULE['capacity'],domains=['KN'],family_ids=['real-object-color','flag-corner-identity'],entrypoint_sha256=code,
        dataset=dict(id='uci-flags-flagpedia-fixed-corner',revision='1',case_count=len(names),content_sha256=data,split_manifest_sha256=qsha,exposure='Public historical table and dated chart, all original model prompts unopened.'),
        acquisition=dict(model_id='External flag observations (CPU)',model_snapshot=data,tokenizer_sha256=digest('UCI-col29 + unmodified RGBA png'),inputs_sha256=data,code_sha256=code,environment_sha256=digest(runtime_identity()),precision='8-bit RGBA and original historical colour labels',seed=3148,generation=dict(model_forward=False),capture=dict(layers=['reference'],readouts=['upper-left 7x7 sample','32x32 layout'],boundary='Decoded PNG pixels versus original field 29, no model activations.')),
        analysis=dict(method_version=METHOD,selection=RULE|dict(sources=sources,aliases=ALIASES),code_sha256=code,scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);pf=c.preflight(plan);save(MAT/'preflight.json',pf);save(MAT/'protocol.json',plan)
    reg=c.start(pf,'flag-corner-reference-'+digest(plan)[:20],'new_acquisition','首次核对标准旗面固定角实物观测和全图形状近邻，估计设计异色对与真正独立的模型测试容量。');save(MAT/'registration.json',reg);print(reg['id'],flush=True)

def colors(rgb):
    a=rgb.astype(float)/255.;hi=a.max(-1);lo=a.min(-1);span=hi-lo;den=np.maximum(span,1e-10);r,g,b=a.transpose(2,0,1)
    hue=np.select([hi==r,hi==g],[(g-b)/den%6,(b-r)/den+2],default=(r-g)/den+4)*60
    sat=span/np.maximum(hi,1e-10)
    labels=np.select([hi<.145,(sat<.19)&(hi>.79),sat<.19,(hue<14)|(hue>=343),(hue<46)&(hi<.64),hue<46,hue<70,hue<174,hue<255,hue<328],['black','white','gray','red','brown','orange','yellow','green','blue','purple'],default='pink')
    return np.array([COLORS.index(str(v)) for v in labels.ravel()],dtype=np.uint8).reshape(hi.shape)
def samples(values,h,w):
    return [(round(f*(h-1)),round(t*(w-1))) for f in values for t in values]
def near_distance(left,right):
    k=len(COLORS)+1;cont=np.bincount((left.astype(int)*k+right).ravel(),minlength=k*k).reshape(k,k)
    i,j=linear_sum_assignment(-cont);return float(1-cont[i,j].sum()/left.size)
def segment_group(items,stage_count):
    families=sorted({r['split_group'] for r in items})
    best_value=None;best=None
    for seed in range(256):
        order=sorted(families,key=lambda k:digest([3148,seed,k]))
        loads=[[0,0,0] for _ in range(stage_count)];assign={}
        for fam in order:
            rr=[r for r in items if r['split_group']==fam];npairs=sum(bool(r['pair']) for r in rr)//2
            j=min(range(stage_count),key=lambda s:tuple(loads[s]) if npairs else (loads[s][2],loads[s][0],loads[s][1]))
            loads[j][0]+=npairs;loads[j][1]+=int(npairs>0);loads[j][2]+=len(rr);assign[fam]=STAGES[j]
        states={}
        for st in STAGES[:stage_count]:
            group=[r for r in items if assign[r['split_group']]==st];paired=[r for r in group if r['pair']]
            states[st]=dict(ids=len(group),pairs=len(paired)//2,groups=len({r['split_group'] for r in group}),strict_groups=len({r['split_group'] for r in paired}),colors=len({r['corner'] for r in group}),pair_colors=len({r['corner'] for r in paired}))
        key=(min(min(v['strict_groups']/6,v['pairs']/12,v['pair_colors']/3) for v in states.values()),min(v['ids'] for v in states.values()),min(v['groups'] for v in states.values()))
        if best_value is None or key>best_value:best_value=key;best=(assign,states)
    return best
def run():
    assert file_sha(ENTRY)==read(MAT/'protocol.json')['entrypoint_sha256'];reg=read(MAT/'registration.json');assert reg['state']=='running'
    sources=read(OUT/'sources.json');assert all(file_sha(OUT/n)==v['sha'] for n,v in sources.items())
    current=read(OUT/'flagpedia-names.json')
    records=[];grids={};used=set();steps=np.linspace(0,.03,7)
    with ZipFile(OUT/'flagpedia-640.zip') as z:
        entries={Path(n).stem:n for n in z.namelist() if n.endswith('.png')};assert len(entries)==254
        mapped={norm(current[k]):k for k in entries};assert len(mapped)==len(entries)
        for row in source_rows():
            assert len(row)==30
            name=row[0];iso=ALIASES.get(name,mapped.get(norm(name)));ref=row[28];old='yellow' if ref=='gold' else ref
            r=dict(case_id=name,code=iso,history=ref,old=old,region=int(row[1]),row=row,year_reference='Collins 1986',missing=[],image=None)
            records.append(r)
            if not iso or iso not in entries:r['missing'].append('historical identity or file unresolved');continue
            assert iso not in used;used.add(iso);r['name']=current[iso];r['name_source']='whitelisted historical spelling' if name in ALIASES else 'normalized exact';r['image']=entries[iso]
            raw=z.read(entries[iso]);im=np.array(Image.open(BytesIO(raw)).convert('RGBA'));h,w=im.shape[:2]
            pts=samples(steps,h,w);rgba=np.array([im[y,x] for y,x in pts]);cols=colors(rgba[:,:3].reshape(7,7,3)).ravel()
            ids=Counter(map(int,cols));dominant,n=ids.most_common(1)[0]
            r.update(pixel_sha=__import__('hashlib').sha256(raw).hexdigest(),size=[w,h],coords_xy=[[x,y] for y,x in pts],rgba=rgba.tolist(),modern=COLORS[dominant],uniform=n/49,opaque=int((rgba[:,3]==255).sum()),design=dict(bars=int(row[7]),stripes=int(row[8]),crosses=int(row[19]),saltire=int(row[20]),triangle=int(row[24])),freq=float(zipf_frequency(r['name'],'en')))
            if r['opaque']!=49:r['missing'].append('corner not wholly opaque')
            if n<49:r['missing'].append('multiple basic colours at sampled corner')
            if old!=r['modern']:r['missing'].append('historical/modern corner disagreement')
            if row[27]=='1' or iso in ('sa','np','py'):r['missing'].append('orientation, text or nonrectangular convention excluded')
            if any(c in r['name'].lower() for c in COLORS+['grey']):r['missing'].append('colour string in English identity')
            if r['missing']:continue
            yy=np.floor((np.arange(32)+.5)*h/32).astype(int);xx=np.floor((np.arange(32)+.5)*w/32).astype(int)
            sub=im[np.ix_(yy,xx)];grid=colors(sub[:,:,:3]);grid[sub[:,:,3]<128]=len(COLORS);grids[iso]=grid;r['corner']=old
    eligible=sorted((r for r in records if not r['missing']),key=lambda r:r['code']);n=len(eligible);assert n>1
    distances=np.zeros((n,n))
    for i,j in combinations(range(n),2):distances[i,j]=distances[j,i]=near_distance(grids[eligible[i]['code']],grids[eligible[j]['code']])
    clusters=fcluster(linkage(squareform(distances),method='complete'),t=.20,criterion='distance')
    graph=nx.Graph();graph.add_nodes_from(map(int,clusters))
    for i,j in combinations(range(n),2):
        if distances[i,j]<=.04:graph.add_edge(int(clusters[i]),int(clusters[j]))
    groupid={c:min(group) for group in nx.connected_components(graph) for c in group}
    edges=nx.Graph()
    for i,r in enumerate(eligible):r.update(cluster=int(clusters[i]),split_group=int(groupid[int(clusters[i])]),pair=None,other=None)
    for i,j in combinations(range(n),2):
        a,b=eligible[i],eligible[j]
        if a['cluster']!=b['cluster'] or a['corner']==b['corner'] or abs(a['freq']-b['freq'])>1.5:continue
        weight=1_000_000_000*int(a['region']==b['region'])+int(1e6*(1-distances[i,j]))-int(100*abs(a['freq']-b['freq']))
        edges.add_edge(i,j,weight=weight)
    for i,j in nx.max_weight_matching(edges,maxcardinality=True):
        a,b=eligible[i],eligible[j];pid='/'.join(sorted([a['code'],b['code']]))
        a.update(pair=pid,other=b['code'],distance=float(distances[i,j]));b.update(pair=pid,other=a['code'],distance=float(distances[i,j]))
    options={k:segment_group(eligible,k) for k in (2,3)}
    def strict(p):return p['ids']>=24 and p['strict_groups']>=6 and p['pairs']>=12 and p['pair_colors']>=3
    k=3 if all(strict(v) for v in options[3][1].values()) else 2
    ass,st=options[k]
    for r in eligible:r['stage']=ass[r['split_group']]
    write_lines(MAT/'case_results.jsonl',records);write_lines(MAT/'panel.jsonl',eligible)
    np.savez_compressed(MAT/'designs.npz',codes=[r['code'] for r in eligible],grids=np.stack([grids[r['code']] for r in eligible]),distance=distances)
    save(MAT/'modern-only.json',sorted(set(entries)-used))
    report=dict(state='completed',run=reg['id'],historical=len(records),modern=len(entries),linked=len(used),eligible=n,invalid=len(records)-n,reason_counts=Counter(why for r in records for why in r['missing']),eligible_colors=Counter(r['corner'] for r in eligible),candidate_pairs=edges.number_of_edges(),distinct_pairs=sum(bool(r['pair']) for r in eligible)//2,clusters=len(set(clusters)),families=len(set(groupid.values())),options={str(q):v[1] for q,v in options.items()},chosen=st,strict_ready=all(strict(v) for v in st.values()),name_ready=all(v['ids']>=24 and v['groups']>=6 and v['colors']>=3 for v in st.values()),unmatched_modern=len(entries)-len(used),nominal_025={str(v):{str(rate):exact_power(v,rate) for rate in (.8,.9)} for v in sorted({12}|{g['pairs'] for g in st.values()})},panel_sha=file_sha(MAT/'panel.jsonl'))
    save(MAT/'conclusion.json',report);print(report,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='run':run()
