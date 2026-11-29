"""Count directionally specified flag bands using text and independent raster scans."""
from collections import Counter
import html
from hashlib import sha1
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

import networkx as nx
import numpy as np
from PIL import Image
from flag_corner_material import ROOT,OUT,MAT,COLORS,colors,norm,near_distance,checked_dir,save,read,rows,write_lines,validate_plan,digest,file_sha
from flag_diagonal_mirror import REV,RAW

D=ROOT/'tests/gpt5/result/flag_band_order_v1'
ENTRY=Path(__file__).resolve(); METHOD='flag-band-text-pixel.v1'
TEXT='field-2081.html';BLOB='b0d12435fbe4ce8fbafedfef7b4583af1bf1ccc5'
ALIASES={'cd':'Congo, Democratic Republic of the','cg':'Congo, Republic of the','bs':'Bahamas, The','gm':'Gambia, The','kr':'Korea, South','kp':'Korea, North','ci':"Cote d'Ivoire",'cv':'Cape Verde','sz':'Swaziland','mm':'Burma','cz':'Czech Republic','mk':'Macedonia','tr':'Turkey','ru':'Russia','vc':'Saint Vincent and the Grenadines','fm':'Micronesia, Federated States of','va':'Holy See (Vatican City)'}
RULE=dict(text='All Flagpedia identities, exact normalized names or enumerated equivalents, no guessing by ISO/FIPS. Use original 2012 CIA field 2081 with verified Git blob. Require an explicit initial two/three horizontal/vertical bands/stripes clause, explicit top/hoist/left at first hue, extract the first N colour occurrences from the base sequence, preserve repeated bands. Gold=yellow, grey=gray, sky/light/dark blue remain basic blue in the label. No inferred orientation from colour labels or model output. Save unchanged author descriptions and exclusion reasons.',
    pixel='Independent versioned Flagpedia 640px original PNG. In original RGB(A) use parent HSV basic-colour classifier. At each coordinate along the band-normal axis use modal basic colour of all opaque transverse pixels in central 94% width; full longitudinal scan except outer 1%. Merge no disjoint sections: consecutive argmax runs must equal textual sequence, and each occupies >=12% of the axis. For text explicitly equal bands, require boundaries within .04 of k/N. Mean transverse support >=.72 for each stripe, individual sampled central axes and raw pixel representatives retained. Pure core-field group requires >=.995 matching pixels across all bands without an emblem word in base design clause. Keep embellished group distinct. Strict new test does not resolve historical/current differences or specific fabric reflectance.',
    family='Build full-grid hue-permutation geometry on 32x32 cells; union when distance <=.04 including colour swaps. Also union legacy parent split groups of the 112 parent reference flags, to retain previous near-design grouping. Earlier measured flag names and all their geometric relatives are discovery-only. Keep untouched components separate. Descriptive feasibility >=8 discovery flags and at least 4 distinct ordered colour sequences. Cross-geometry evidence needs >=12 identities and 6 independent shapes in each stage. Keep empty and insufficient strata, no retroactive reassignment. Exclude basic-color substrings in model-facing names. Report layer fields and causality separately.')
def sources():
    p=(D/TEXT).read_bytes();assert sha1(b'blob '+str(len(p)).encode()+b'\x00'+p).hexdigest()==BLOB
    history=read(D/'history.json')
    assert history['hits'][0]['total']==history['hits'][1]['total']==0
    hashes=read(OUT/'sources.json')
    for n,v in hashes.items():assert file_sha(OUT/n)==v['sha']
    return dict(git_commit=REV,field=RAW+'fields/2081.html',git_blob=BLOB,html=file_sha(D/TEXT),images=hashes,parent=history['parents'])
def plain(s):return ' '.join(html.unescape(re.sub('<[^>]*>',' ',s)).split())
def corpus():
    text=(D/TEXT).read_text('utf8',errors='replace');ans={}
    for tag in re.findall(r'<table\b[^>]*\bid="[a-z]{2}"[^>]*>[\s\S]*?</table>',text,re.I):
        name=re.search(r'class="fl_region"><a [^>]+>(.*?)</a>',tag,re.S)
        wording=re.search(r'<td class="category_data"[^>]*>(.*?)</td>',tag,re.S)
        if name and wording:ans[norm(plain(name[1]))]=(plain(name[1]),plain(wording[1]))
    assert len(ans)>235
    return ans
def prepare():
    checked_dir(D,600*2**20,operation='冻结真实旗面条带图文对应');ids=read(OUT/'flagpedia-names.json');qs=[dict(case_id=k,name=v,objective='verify stripe order, axis and borders from text and native pixels') for k,v in ids.items()]
    write_lines(D/'questions.jsonl',qs);src=sources();old=read(MAT/'protocol.json');h=file_sha(ENTRY)
    plan=old|dict(title='原版旗面描述与原图逐线核对：二条或三条色带的位置、顺序和设计家族',objective='哪些真实旗面能在独立出版的文字和逐条像素中得到同一有方向的颜色次序？',hypothesis='同一几何可有多种真实颜色排列，独立几何数将明显小于物品数。',principle=RULE['pixel'],criteria=RULE['family'],entrypoint_sha256=h,
        dataset=old['dataset']|dict(id='ordered-flag-bands-across-published-text-and-image',case_count=len(qs),content_sha256=digest(src),split_manifest_sha256=file_sha(D/'questions.jsonl'),exposure='Upper corner and diagonal experiments were previously exposed only for the documented parent identities.'),
        acquisition=old['acquisition']|dict(model_id='Physical-design references (CPU)',model_snapshot=digest(src),inputs_sha256=digest(src),tokenizer_sha256=digest('2012 English published stripe descriptions + 2D native RGBA'),code_sha256=h,seed=3163,capture=dict(layers=['raster and original text'],readouts=['full transverse stripe support','49 native samples per band'],boundary=RULE['pixel'])),
        analysis=dict(method_version=METHOD,selection=RULE|dict(sources=src,aliases=ALIASES),code_sha256=h,scoring_sha256=digest(RULE),required_artifact_roles=['script','questions','results','case_results','evidence']))
    validate_plan(plan);save(D/'protocol.json',plan)
def extract(desc):
    base=desc.split(';')[0].split('note:')[0].lower()
    m=re.match(r'^(two|three)\s+(?:(equal|unequal)\s+)?(horizontal|vertical)\s+(?:bands|stripes)\s+of\s+',base)
    if not m:return None
    n=2 if m[1]=='two' else 3;axis=m[3];tail=base[m.end():]
    terms=list(re.finditer(r'\b('+'|'.join(COLORS+['gold','grey'])+r')\b',tail))
    if len(terms)<n:return None
    seq=[{'gold':'yellow','grey':'gray'}.get(t[0],t[0]) for t in terms[:n]]
    between=tail[terms[0].end():terms[1].start()]
    if not re.search(r'\b(top|upper)\b' if axis=='horizontal' else r'\b(hoist|left)\b',between):return None
    return dict(axis=axis,seq=seq,equal=m[2]=='equal',base=base,emblem=bool(re.search(r'\b(emblem|seal|shield|coat of arms|star|stars|crest|symbol|disk|disc|triangle|cross|tree|leaf|trident|eagle|canton|wheel|eagle|crown)\b',base)))
def scan(im,ref):
    lab=colors(im[:,:,:3]);lab[im[:,:,3]!=255]=len(COLORS)
    a=lab if ref['axis']=='horizontal' else lab.T
    n,m=a.shape;x0,x1=round(.01*(n-1)),round(.99*(n-1));cross=a[x0:x1+1,round(.03*(m-1)):round(.97*(m-1))+1]
    hist=np.stack([(cross==k).mean(1) for k in range(len(COLORS)+1)],1);mode=hist.argmax(1)
    edges=np.r_[0,1+np.flatnonzero(mode[1:]!=mode[:-1]),len(mode)]
    idx=mode[edges[:-1]].tolist();observed=[(COLORS+['transparent'])[k] for k in idx]
    borders=((edges[1:-1]+x0)/n).tolist();agreement=[]
    for i,k in enumerate(idx):agreement.append(float(hist[edges[i]:edges[i+1],k].mean()))
    fail=[]
    if observed!=ref['seq']:fail.append('scan ordered sequence differs from text')
    if min(np.diff(edges))/n<.12:fail.append('band too narrow or fragmented')
    if min(agreement)<.72:fail.append('insufficient transverse support')
    if ref['equal'] and (len(borders)!=len(ref['seq'])-1 or any(abs(v-(i+1)/len(ref['seq']))>.04 for i,v in enumerate(borders))):fail.append('equal-width boundaries disagree')
    points=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        band=[]
        for along in np.linspace(.25,.75,7):
            for side in np.linspace(.08,.92,7):
                p,q=x0+round(lo+along*(hi-lo-1)),round(side*(m-1));y,x=(p,q) if ref['axis']=='horizontal' else (q,p)
                band.append([int(x),int(y),*im[y,x].tolist()])
        points.append(band)
    return dict(observed=observed,boundaries=borders,shares=agreement,issues=fail,points=points,purity=float(hist[np.arange(len(mode)),mode].mean()),scan_origin=x0,scan_width=n,transverse_counts=np.rint(hist*cross.shape[1]).astype(int).tolist())
def run():
    assert (D/'registration.json').exists() and file_sha(ENTRY)==read(D/'protocol.json')['entrypoint_sha256']
    sources();text=corpus();old=rows(MAT/'panel.jsonl');legacy={r['code']:r['split_group'] for r in old}
    seen=set()
    for ack in (read(OUT/'closeout-behavior.json'),read(OUT/'diagonal-parts/model/closeout.json')):
        seen.update(r['code'] for r in rows(ROOT/ack['work']/'case_results.jsonl') if 'output' in r)
    refs=[];grids={}
    with ZipFile(OUT/'flagpedia-640.zip') as z:
        paths={Path(n).stem:n for n in z.namelist() if n.endswith('.png')}
        for q in rows(D/'questions.jsonl'):
            code=q['case_id'];r=dict(q,missing=[],legacy=legacy.get(code),exposed=code in seen);refs.append(r)
            aliases={norm(q['name']),norm(ALIASES.get(code,''))};matches={text[k] for k in aliases if k in text}
            if len(matches)!=1:r['missing'].append('no unique published identity');continue
            name,desc=matches.pop();r.update(published_name=name,description=desc);ref=extract(desc)
            if not ref:r['missing'].append('no explicit ordered 2/3-band clause and starting side');continue
            if code not in paths:r['missing'].append('no chart image');continue
            if any(c in q['name'].lower() for c in COLORS+['grey']):r['missing'].append('basic colour in item name');continue
            im=np.asarray(Image.open(BytesIO(z.read(paths[code]))).convert('RGBA'));r.update(image=paths[code],measurement=scan(im,ref),reference=ref);r['missing']+=r['measurement']['issues']
            if r['missing']:continue
            r['decoration']='plain' if not ref['emblem'] and r['measurement']['purity']>=.995 else 'embellished or nonuniform'
            h,w=im.shape[:2];yy=((np.arange(32)+.5)*h/32).astype(int);xx=((np.arange(32)+.5)*w/32).astype(int);sub=im[np.ix_(yy,xx)]
            grid=colors(sub[:,:,:3]);grid[sub[:,:,3]<128]=len(COLORS);grids[code]=grid
    good=[r for r in refs if not r['missing']];graph=nx.Graph();graph.add_nodes_from(grids)
    for j,r in enumerate(good):
        for v in good[:j]:
            if (r['legacy'] is not None and r['legacy']==v['legacy']) or near_distance(grids[r['case_id']],grids[v['case_id']])<=.04:graph.add_edge(r['case_id'],v['case_id'])
    for codes in nx.connected_components(graph):
        rel={legacy[c] for c in codes if c in legacy};exposure=bool(codes&seen or rel&{legacy[k] for k in seen if k in legacy})
        for r in good:
            if r['case_id'] in codes:r.update(family=min(codes),stage='discovery' if exposure else 'reserve')
    write_lines(D/'case_results.jsonl',refs)
    report={}
    for st in ('discovery','reserve'):
        g=[r for r in good if r['stage']==st];report[st]=dict(n=len(g),families=len({r['family'] for r in g}),ordered_patterns=len({tuple(r['reference']['seq']) for r in g}),axes=Counter(r['reference']['axis'] for r in g),decoration=Counter(r['decoration'] for r in g),family_sizes=Counter(r['family'] for r in g),exposed=sum(r['exposed'] for r in g))
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],raw=len(refs),admitted=len(good),missing=Counter(e for r in refs for e in r['missing']),panels=report,behavior_ready=report['discovery']['n']>=8 and report['discovery']['ordered_patterns']>=4,independent_ready=all(s['n']>=12 and s['families']>=6 for s in report.values())))
    print(report,flush=True)
if __name__=='__main__':
    import sys
    {'prepare':prepare,'run':run}[sys.argv[1]]()
