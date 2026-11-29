"""Register and retrieve the pinned contributor workbooks for the external colour audit."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
from pathlib import Path
from urllib.parse import quote, urlencode
import sys
import time

import requests

from bird_photo_spectrum_join import D as PARENT
from bird_spectra_source import OUT, REPO
from bird_part_material import Client, checked_dir, digest, file_sha, read, save, validate_plan, write_lines

D = OUT.parent / 'bird_multisource_v1'
ENTRY = Path(__file__).resolve()
METHOD = 'bird-multiple-contributors-voucher-overlap.v1'
RULE = {
    'scope': 'All fourteen pinned author source files inclusive of previously collected Gomez. Collect the other thirteen; verify git object id and SHA256. Distinguish contributors, original workbooks/sheets, and archive members. No photographs or model runs. Attribute original authors and label-light environment. CUB independent photo individuals not guaranteed, ages/sex mostly unknown.',
    'screen': 'Reuse frozen original CUB training/holdout dominant-hue rules and USGS identity screens from Phase3157. Keep both the full physical colour-name calibration population and name-clean future language population. Attach original case/worksheet/row and voucher keys, no held-out measurements used to tune thresholds. These are material counts in previously opened photos.',
    'identity': 'Use exact case/spacing-normalised binomials in named source taxonomy, with authors documented alternative taxon fields marked separately. Retain unknowns; do not merge taxonomic splits/lumps, genus matches or spelling similarities. An independent nomenclatural source is necessary for extra synonym claims. Require same exact back/belly/breast/crown/forehead/nape/throat and >=2 distinct catalogued specimens per explicitly recorded binary sex. Unverified bare individual/scan numbers never count. Qualify voucher with museum or explicit catalogue prefix; conflicting species/sex for nominal voucher exclude globally. Exact duplicate numeric visible-band curves with different specimen keys remove all implicated birds. Track cross-file repeated vouchers and curves; count a specimen only once. Spectrum unit interpretation is per author source, require 151 finite nonnegative 2nm bins, nonzero integral. Preserve raw scale; use normalized shape only where scale unresolved. Count permissive upper bounds even where identity cannot be certified.',
    'gate': '48 distinct genera (24 development, 24 independent evaluation) with at least four basic hues supported by at least four genera each. Report strict human-physical intersection, and lexical eligibility separately; two-part contrasts also separate. If insufficient, report remaining gap including unmatched identity and independent lab coverage. No model forward or activation inference from counts. If sufficient, freeze a separate new predictive experiment before analysing calibration on independent unexposed sources or testing Qwen.',
}

def register(token):
    checked_dir(D, 3 * 2**30, operation='跨研究组馆藏标本覆盖核验')
    client = Client(token_file=token)
    prior = read(PARENT / 'closeout.json')
    ack = client.request('/runs/' + prior['run'] + '/receipt?verify=true')
    assert ack['readback_verified'] and ack['receipt_sha256'] == prior['receipt'] and not ack['missing_core_roles']
    lookup = []
    for k, v in [('method', METHOD), ('q', 'BirdColorBase'), ('q', '鸟种'), ('q', '光谱')]:
        x = client.request('/runs?' + urlencode({k: v, 'limit': 20}))
        lookup.append({'key': [k,v], 'total': x['total'], 'runs': [s['id'] for s in x['items']]})
    save(D / 'historical-query.json', lookup)
    tree = read(OUT / 'source-tree.json')
    files = [f for f in tree['files'] if f['path'].startswith('Data_from_each_Research_Group/')]
    assert len(files) == 14
    hashes = {i['name']:i['sha256'] for i in ack['artifacts']}
    for name in ['case_results.jsonl','conclusion.json','protocol.json']:
        assert file_sha(PARENT/name)==hashes[name]
    save(D / 'parents.json', dict(run=prior['run'], receipt=prior['receipt'], files=hashes, tree=tree))
    write_lines(D / 'questions.jsonl', [dict(id=f['git_blob'], question='Which independent museum specimens and photo-labelled species/parts can be matched?', **f) for f in files])
    code = file_sha(ENTRY)
    plan = read(OUT/'gomez/protocol.json')
    plan.update(title='馆藏羽色与人类照片色名的交集：十四份贡献者数据的独立标本审计',objective='跨研究组扩展是否足以按独立属检验实测羽色如何支持人类色名？',hypothesis='加入其余十三文件后材料足以覆盖四十八属，并保留四个基本色各四属。',alternatives='同一标本跨组重复，资料缺少性别、羽区、独立馆藏号或可见标签，种名更换。',principle=RULE['identity'],criteria=RULE['gate'],entrypoint_sha256=code)
    key=digest([tree['commit'],files])
    plan['dataset'].update(id='BirdColorBase-all-contributors-with-CUB',case_count=len(files),content_sha256=file_sha(D/'questions.jsonl'),split_manifest_sha256=digest(RULE),exposure='Gomez and CUB exposed, thirteen new workbook measurements not inspected.')
    plan['acquisition'].update(model_id='BirdColorBase contributors (external measurements, CPU)',model_snapshot=key,inputs_sha256=key,code_sha256=code,seed=3158)
    plan['analysis'].update(method_version=METHOD,selection=RULE|dict(parent=prior['run'],tree=tree['url']),scoring_sha256=digest(RULE),code_sha256=code)
    validate_plan(plan)
    pf=client.preflight(plan);save(D/'protocol.json',plan);save(D/'preflight.json',pf)
    regfile=D/'registration.json'
    if regfile.exists():
        assert read(regfile)['id']=='bird-contributors-'+digest(plan)[:20]
        return
    assert lookup[0]['total']==0, 'Existing registration requires exact reuse check'
    reg=client.start(pf,'bird-contributors-'+digest(plan)[:20],'new_acquisition','已审阅单作者和双来源容量；新增其余十三文件，检验相同标本跨组重复和人类部位色名的覆盖。')
    save(regfile,reg);print(reg['id'],flush=True)

def local(f):
    name=Path(f['path']).name
    return OUT/'gomez'/name if name.startswith('Gomez_') else D/'originals'/name

def blob(path):
    h=sha1(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as inp:
        while data:=inp.read(2**20): h.update(data)
    return h.hexdigest()

def sources():
    assert read(D/'registration.json')['state']=='running'
    assert file_sha(ENTRY)==read(D/'protocol.json')['entrypoint_sha256']
    checked_dir(D/'originals',3*2**30,operation='按原作者版本获取羽色工作簿')
    tree=read(D/'parents.json')['tree']
    files=sorted((f for f in tree['files'] if f['path'].startswith('Data_')),key=lambda f:('Dunn.Armenta' not in f['path'],f['path']))
    def fetch(f):
        p=local(f);url='https://raw.githubusercontent.com/'+REPO+'/'+tree['commit']+'/'+quote(f['path'])
        if not p.is_file() or blob(p)!=f['git_blob']:
            tmp=p.with_suffix(p.suffix+'.download')
            for attempt in range(3):
                try:
                    with requests.get(url,stream=True,timeout=(20,70)) as res:
                        res.raise_for_status()
                        with tmp.open('wb') as dst:
                            for b in res.iter_content(1024**2):dst.write(b)
                    if blob(tmp)!=f['git_blob']:raise ValueError('Author source checksum mismatch')
                    tmp.replace(p);break
                except (requests.RequestException,ValueError):
                    if attempt==2:raise
                    time.sleep(1+attempt*2)
        return dict(**f,sha256=file_sha(p),bytes=p.stat().st_size,url=url)
    start=time.monotonic()
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,r in enumerate(pool.map(fetch,files),1):
            results.append(r);elapsed=time.monotonic()-start
            line=f'{i}/{len(files)} {r["path"]} {r["bytes"]} bytes elapsed {elapsed:.0f}s estimated remaining {elapsed*(len(files)-i)/i:.0f}s'
            print(line,flush=True)
            with (D/'download.log').open('a',encoding='utf8') as out:print(line,file=out)
            save(D/'source-files.json',results)
if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='sources':sources()
