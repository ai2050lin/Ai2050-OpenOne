"""Verify both ends of the same flag drawing in two explicitly oriented publications."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
import sys
from urllib.parse import urljoin, urlparse
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from PIL import Image
import requests
from flag_corner_material import MAT, OUT, ALIASES, ROOT, COLORS, checked_dir, validate_plan, read, rows, norm, colors, samples, file_sha, digest, save, write_lines

D=OUT/'diagonal-parts';ENTRY=Path(__file__).resolve()
URL='https://start.csail.mit.edu/mirror/cia.gov/library/publications/the-world-factbook/docs/flagsoftheworld.html'
METHOD='dual-flag-diagonal-coordinate-capacity.v1'
RULE=dict(reference='Preserve the initial strict UCI test, for which discovery has one true changed item. The public field has contradictory naming and documentation. Add the original CIA World Factbook chart as preserved by MIT. Use exact normalized published names or original upper-corner historical names, never match different country code systems directly. Map only a predetermined short list of equivalent names. Record source URL, native pixels, file hashes, version-bound and possible common design ancestry. These are renditions of a standard design, not photographed textile specimens.',
    geometry='For each of both named corners, require 49 opaque, identical basic-colour bins on each of two original native-resolution images at positions 1%..4% inset from both axes, plus the 0..3% edge in the Flagpedia drawing. Orientation is upper-left versus lower-right facing viewer. Use exactly parent basic RGB classifier. Preserve all pixel values and endpoints incl bottom-left, contradictions and UCI column as a separate source. Upper pair must also match parent verified historical colour. Reject identical decoded entire RGBA rasters; separately record shared source uncertainty. If either model-stage panel fails >=12 distinct-colour items/6 groups/3 colours and >=6 same-colour controls, retain this capacity and design new grouping before any paired model outcomes are opened. Parent upper prompts and outputs used only as indicated in further study. Raw published measurements rather than generated values.')
class FlagIndex(HTMLParser):
    def __init__(self):super().__init__();self.items={}
    def handle_starttag(self,tag,attrs):
        if tag!='img':return
        a=dict(attrs);name=a.get('alt','');path=a.get('src','')
        if not name.startswith('Flag of ') or not path.startswith('../graphics/flags/large/'):return
        key=norm(name[8:]);assert key not in self.items
        self.items[key]=dict(published_name=name[8:],url=urljoin(URL,path))

def prepare():
    checked_dir(D,200*2**20,operation='第三份实物图册材料冻结')
    hist=read(D/'historical-search.json');assert not hist['hits'][0]['total']
    parser=FlagIndex();parser.feed((D/'factbook-index.html').read_text(encoding='utf8',errors='replace'))
    assert len(parser.items)>230
    alias={'bs':'Bahamas, The','gm':'Gambia, The','cg':'Congo, Republic of the','cd':'Congo, Democratic Republic of the','kr':'Korea, South','kp':'Korea, North','vi':'Virgin Islands','ci':"Cote d'Ivoire",'sz':'Swaziland','mm':'Burma','tl':'Timor-Leste','cv':'Cape Verde','vc':'Saint Vincent and the Grenadines','lc':'Saint Lucia','kn':'Saint Kitts and Nevis','va':'Holy See (Vatican City)'}
    questions=[]
    for r in rows(MAT/'panel.jsonl'):
        found={parser.items[norm(n)]['url']:parser.items[norm(n)] for n in (r['name'],r['case_id'],alias.get(r['code'],'')) if norm(n) in parser.items}
        assert len(found)<=1
        questions.append(dict(case_id=r['code'],name=r['name'],iso=r['code'],parent_group=r['split_group'],stage=r['stage'],source=next(iter(found.values()),None),prompt='Do the two renditions agree at each explicitly located opposite corner?'))
    write_lines(D/'source-questions.jsonl',questions);p=read(MAT/'protocol.json');code=file_sha(ENTRY);s=file_sha(D/'source-questions.jsonl')
    srcs={n:file_sha(D/n) for n in ('historical-search.json','factbook-index.html','both-corners.jsonl','plan.json')}
    archive=p|dict(title='原始旗色资料的左右歧义与两份有方向图样的双角验证',objective='公开的右下字段描述自相矛盾，独立出版的两套有明确坐标的图样能否给同一版面两角提供可复核色名？',principle=RULE['geometry'],criteria=RULE['geometry'],hypothesis='补入有原像素和明确角位置的图册可改善异色设计覆盖。',entrypoint_sha256=code,
      dataset=p['dataset']|dict(id='two-published-atlas-diagonal',case_count=len(questions),content_sha256=digest(srcs),split_manifest_sha256=s),
      acquisition=p['acquisition']|dict(model_id='Published physical-design references (CPU)',model_snapshot=digest(srcs),inputs_sha256=s,code_sha256=code,tokenizer_sha256=digest('original 2D native pixel coordinates'),seed=3161,capture=dict(layers=['external'],readouts=['upper-left','bottom-left','bottom-right'],boundary=RULE['geometry'])),
      analysis=dict(method_version=METHOD,selection=RULE|dict(archive_index=URL,source_hashes=srcs,aliases=alias),code_sha256=code,scoring_sha256=digest(RULE),required_artifact_roles=['evidence','results','script','questions','case_results']))
    validate_plan(archive);save(D/'reference-protocol.json',archive)

def fetch(q):
    site=q['source'];dest=D/'factbook'/str(q['iso']+'.gif')
    if not site:return None
    url=site['url'];assert urlparse(url).netloc=='start.csail.mit.edu' and url.endswith('-lgflag.gif')
    if not dest.exists():
        for attempt in range(3):
            try:
                r=requests.get(url,timeout=(12,30));r.raise_for_status();assert r.content[:3]==b'GIF';dest.write_bytes(r.content);break
            except requests.RequestException:
                if attempt==2:raise
    return file_sha(dest)

def corners(im,values):
    h,w=im.shape[:2];base=samples(values,h,w);result={}
    for key in ('upper','left','lower'):
        yx=[(y if key=='upper' else h-1-y,w-1-x if key=='lower' else x) for y,x in base]
        rgba=np.stack([im[y,x] for y,x in yx]);c=colors(rgba[:,:3].reshape(7,7,3)).ravel()
        result[key]=dict(xy=[[x,y] for y,x in yx],rgba=rgba.tolist(),colour=COLORS[int(c[0])] if np.all(c==c[0]) and np.all(rgba[:,3]==255) else None)
    return result

def run():
    reg=read(D/'reference-registration.json');p=read(D/'reference-protocol.json');assert reg['state']=='running' and file_sha(ENTRY)==p['entrypoint_sha256']
    qs=rows(D/'source-questions.jsonl');assert file_sha(D/'source-questions.jsonl')==p['acquisition']['inputs_sha256']
    old={r['code']:r for r in rows(D/'both-corners.jsonl')};checked_dir(D/'factbook',100*2**20,operation='公开图册原图')
    with ThreadPoolExecutor(max_workers=5) as ex:
        hashes={}
        for i,(q,h) in enumerate(zip(qs,ex.map(fetch,qs))):
            hashes[q['iso']]=h
            if i%16==0:print('图册接收',i+1,'/',len(qs),flush=True)
    data=[];inset=np.linspace(.01,.04,7)
    with ZipFile(OUT/'flagpedia-640.zip') as z:
        for q in qs:
            tag=q['iso'];o=old[tag];r=dict(q,strict_uci=not o['missing'],historical_bottom=o['historical_bottom'],missing=[],upper=o['corner'],lower=o['right']['colour']);data.append(r)
            if not hashes[tag]:r['missing'].append('unmatched author name');continue
            other=np.asarray(Image.open(D/'factbook'/(tag+'.gif')).convert('RGBA'));raw=z.read(o['image']);flag=np.asarray(Image.open(BytesIO(raw)).convert('RGBA'))
            ao=corners(other,inset);bo=corners(flag,inset)
            r.update(factbook_sha=hashes[tag],flagpedia_sha=sha256(raw).hexdigest(),factbook_size=list(other.shape[:2]),flagpedia_size=list(flag.shape[:2]),factbook=ao,flagpedia=bo)
            for k in ('upper','lower'):
                vals=[ao[k]['colour'],bo[k]['colour'],r[k]]
                if None in vals or len(set(vals))!=1:r['missing'].append(k+' grid mixed or publications disagree')
            if flag.shape==other.shape and np.array_equal(flag,other):r['missing'].append('identical decoded images')
    write_lines(D/'reference-cases.jsonl',data)
    rep={}
    for st in ('discovery','confirm'):
        group=[c for c in data if c['stage']==st and not c['missing']]
        d=[c for c in group if c['upper']!=c['lower']];ng=len({c['parent_group'] for c in d});nc=len({c[k] for c in d for k in ('upper','lower')})
        rep[st]=dict(items=len(group),different=len(d),different_groups=ng,hues=nc,same=len(group)-len(d),ready=len(d)>=12 and ng>=6 and nc>=3 and len(group)-len(d)>=6)
    save(D/'reference-results.json',dict(run=reg['id'],downloaded=sum(bool(x) for x in hashes.values()),gates=rep,strict_only={st:{key:sum(c['strict_uci'] and c['stage']==st and ((c['upper']==c['lower'])==(key=='same')) for c in data) for key in ('same','different')} for st in ('discovery','confirm')},source_versions=p['analysis']['selection']['source_hashes']))
    print(rep,flush=True)
if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]]()
