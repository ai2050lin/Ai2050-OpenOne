"""Bound the real overlap between physical spectra and independent human part-colour records."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
import gzip
import json
import shutil
import sys
import numpy as np
from bird_part_material import OUT as PHOTO,ROOT,PARTS,Client,checked_dir,file_sha,digest,read,save,validate_plan,write_lines
from bird_spectra_pilot import D as SPEC
from bird_part_measure import COLORS
from readback_produce_state import verify

D=PHOTO.parent/'bird_photo_spectrum_join_v1'
ENTRY=Path(__file__).resolve()
METHOD='bird-spectrum-human-part-identity-capacity.v1'
RULE=dict(scope='Reuse both closed parent studies. Count exact species (binomial with case/spacing normalisation only) and exact named patch among seven parts. Preserve all 200 CUB classes, unmatched source names and original identifiers. No fuzzy genus-only joins or assumed semantic equivalence in anatomical labels. Unlinked synonyms remain unknown.',
    physical='Only the verified MNHN specimen subset with unique individual ID and no cross-individual repeat scans. At least two individual IDs per recorded sex for a strict species/patch; report any one sex and either sex separately. This is marginal alignment of populations; the photographed individuals are not the sampled museum specimens; photos do not identify sex or age. Do not infer a human colour name from spectra at this stage.',
    human='Jointly require original visible body keypoint, probably/definitely positive unique basic hue, and no additional unmapped positive colour. Freeze candidate from official training photos (>=10 eligible images, top hue frequency >=.65, absolute gap to runner-up >=.25); test its fixed mode on >=8 untouched-split images with >=.60 agreement. Photos have already been analysed in parent; this lookup is retrospective, no new independent biological observations.',
    tiers='Report exact species overlap, any literal patch, train-stable human reference, held-supported human reference, strict donor counts in both sexes, then cue- and exposure-clean model names from both native and revised English screens. For each tier give species, genera and species×patch cells. Report reference colour coverage and joint material with >=2 matched parts of distinct reference colours within a species. Archive individual source row pointers and photo IDs, no copy of raw images or spectra. Unmatched classes and disputed/ambiguous inputs are explicit.',
    gate='Decide separately whether the existing two sources can power calibration on separate development and test genera. At least 24 distinct qualifying genera in each half, hence >=48 in the intersection, plus >=4 basic hues each supported by >=4 genera. If even the unrestricted exact-species count is below 48 the frozen study cannot run here. Assess stricter paired-part capacity and future no-cue text separately. No classifier, GPU, knowledge or circuit claim in this capacity audit.')
def prepare(token):
    checked_dir(D,40*2**20,operation='光谱与逐图色词的同一身份部位材料查重')
    c=Client(token_file=token);hits=[]
    for k,x in [('method',METHOD),('q','光谱'),('q','身体部位'),('q','BirdColorBase')]:
        s=c.request('/runs?'+urlencode({k:x,'limit':10}));hits.append(dict(q=[k,x],total=s['total'],runs=[i['id'] for i in s['items']]))
    save(D/'history.json',hits);assert hits[0]['total']==0
    parents={}
    for source,files in [(PHOTO,['birds.json','identity-audit.json','case_results.jsonl.gz','questions.jsonl','protocol.json']),(SPEC,['voucher-audit/specimen-index.json','reviewed-results.json'])]:
        local=read(source/'closeout.json');ack=c.request('/runs/'+local['run']+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles'] and ack['receipt_sha256']==local['receipt']
        ha={i['name']:i['sha256'] for i in ack['artifacts']}
        parents[source.name]=dict(run=local['run'],receipt=local['receipt'],files={n:file_sha(source/n) for n in files})
        assert all(ha[n]==sha for n,sha in parents[source.name]['files'].items())
    save(D/'parents.json',parents);code=file_sha(ENTRY)
    plan=read(PHOTO/'protocol.json');plan.update(title='同一鸟种同一羽区是否同时有实物光谱与人类色词：双来源严格交集',objective='两批已归档资料能否不依赖名称近似配对，提供足够多的同一物种、同一羽区、带双性别标本与照片标签的独立属？',hypothesis='经过馆藏号、照片可见性和分类名称复核，两来源仍共同覆盖至少 48 个属。',alternatives='两地鸟类区系不同、不同部位词、性别缺失和分类学更名使可用数据远少于各自规模。',principle=RULE['tiers'],criteria=RULE['gate'],entrypoint_sha256=code,
        analysis=dict(method_version=METHOD,selection=RULE|dict(parents=parents),code_sha256=code,scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);pf=c.preflight(plan);save(D/'preflight.json',pf);save(D/'protocol.json',plan)
    par=parents[PHOTO.name]['run'];assert any(x['run_id']==par and x['suggestion']=='reuse_acquisition' for x in pf['matches'])
    reg=c.start(pf,'bird-part-spectrum-crosswalk-'+digest(plan)[:16],'analysis_only','首次将两份正式归档资料精确对到同一物种、具名羽区，检查照片色词与两个性别馆藏标本光谱是否共同覆盖足够独立属。',par)
    save(D/'registration.json',reg);print(reg['id'],flush=True)

def run():
    assert read(D/'protocol.json')['entrypoint_sha256']==file_sha(ENTRY) and read(D/'registration.json')['state']=='running'
    sources=read(D/'parents.json')
    for folder in (PHOTO,SPEC):assert all(file_sha(folder/n)==h for n,h in sources[folder.name]['files'].items())
    m=read(SPEC/'voucher-audit/specimen-index.json');b=read(PHOTO/'birds.json');warnings=read(PHOTO/'identity-audit.json')['extra']
    sp=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for i,r in enumerate(m):sp[r['species'].lower()][r['patch'].lower()][r['sex']].append((i,r['individual']))
    counts=defaultdict(lambda:defaultdict(list))
    with gzip.open(PHOTO/'case_results.jsonl.gz','rt',encoding='utf8') as src:
        for line in src:
            p=json.loads(line)
            for a in p['parts']:
                if a['strict']:counts[p['sid'],a['part'],p['split']][a['strict']].append(p['id'])
    rows=[];tiers=defaultdict(list)
    for r in b:
        scientific=(r['taxon'] or '').lower();eligible=not r['reasons'] and str(r['id']) not in warnings;record=dict(bird=r['id'],name=r['name'],scientific=r['taxon'],matched=scientific in sp,eligible_name=eligible,parts={})
        for part in PARTS:
            pre=counts[r['id'],part,'train'];held=counts[r['id'],part,'test'];rank=sorted(((len(v),c) for c,v in pre.items()),reverse=True)
            tr=sum(map(len,pre.values()));he=sum(map(len,held.values()));mode=rank[0][1] if rank else None
            tgood=bool(mode and tr>=10 and rank[0][0]>=.65*tr and rank[0][0]-(rank[1][0] if len(rank)>1 else 0)>=.25*tr)
            hgood=tgood and he>=8 and len(held.get(mode,[]))>=.60*he
            arms=sp.get(scientific,{}).get(part,{})
            two=min(len(arms.get('male',[])),len(arms.get('female',[])))>=2
            flags=dict(exact_species=record['matched'],same_patch=bool(arms),stable_train=bool(arms) and tgood,held_mode=bool(arms) and hgood,both_sexes=two and hgood,text_clean=two and hgood and eligible)
            for k,v in flags.items():
                if v:tiers[k].append((r['taxon'],part,mode))
            record['parts'][part]=dict(mode=mode,train=pre,held=held,source_indices=dict(arms),flags=flags)
        rows.append(record)
    write_lines(D/'case_results.jsonl',rows)
    levels={}
    for k in ('exact_species','same_patch','stable_train','held_mode','both_sexes','text_clean'):
        v=tiers[k];unique={s for s,p,c in v};hues={c:{s.split()[0] for s,p,z in v if z==c} for s,p,c in v if c}
        multi={s for s in unique if len({c for sp_,p,c in v if sp_==s and c})>=2}
        levels[k]=dict(species=len(unique),genera=len({s.split()[0] for s in unique}),cells=(None if k=='exact_species' else len(v)),hues={c:len(g) for c,g in hues.items()},different_parts_species=len(multi))
    lev=levels['both_sexes'];s=dict(run=read(D/'registration.json')['id'],state='completed',photos_species=len(b),spec_source_species=len(sp),levels=levels,ready=lev['genera']>=48 and sum(v>=4 for v in lev['hues'].values())>=4,identity_matches=[r['scientific'] for r in rows if r['matched']],model_forwards=0)
    save(D/'conclusion.json',s)
    names='、'.join(s['identity_matches']) or '无'
    lines=['# 哪些鸟种的同一羽区同时具有光谱和人类色名？','',
        f"在照片侧的 {len(b)} 个鸟类类别和馆藏光谱侧的 {len(sp)} 个有合格标本数据的鸟种间，用学名精确配对。照片训练集用于确定最常见色，原照片测试集用于复核；两批照片都已在父研究打开。标本与照片来自不同个体，照片缺少可用性别标记。下面是对这两份已确认来源的材料审计。",'',
        '|匹配步骤|物种|属|物种×羽区|','|---|---:|---:|---:|']
    for k,lab in [('exact_species','学名相同'),('same_patch','同一具名部位均有物理测量'),('stable_train','训练照片支持一个主要色词'),('held_mode','留出照片也支持该色词'),('both_sexes','两种性别每个羽区各至少两件标本'),('text_clean','再排除名称颜色线索与已测名称')]:
        q=levels[k];lines.append(f"|{lab}|{q['species']}|{q['genera']}|{q['cells'] if q['cells'] is not None else '—'}|")
    lines+=['','物种级精确交集为 '+names+'。',f"在双性别且有照片参照的面板中，同时出现两个不同参照色部位的物种数为 {lev['different_parts_species']}。用于训练与独立检验需要至少 48 属，另要求至少四种色各有四属支持。当前材料门"+('达到。' if s['ready'] else '未过。')+'允许重新检查历史异名的权威来源，但在确认一一对应之前保留未匹配。未做拟合或模型推理。',
        '', '逐项交叉表保存照片 ID、物种与羽区、照片投票和参照、馆藏号与对应原曲线索引。谱形已可跨个体预测；要把它变为可靠的英语基本色词，需要同一测量对象的足够标签，或者在独立标本上验证有人类色词的标准色样标定。']
    (D/'光谱与人类色名-材料交集.md').write_text('\n'.join(lines)+'\n',encoding='utf8');(D/'output.log').write_text(json.dumps(levels,ensure_ascii=False)+'\n',encoding='utf8');print(levels,flush=True)

def archive(token):
    c=Client(token_file=token);s=read(D/'conclusion.json');shutil.copyfile(ENTRY,D/'test.py');shutil.copyfile(PHOTO/'questions.jsonl',D/'questions.jsonl')
    roles={'test.py':'script','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol','preflight.json':'reproducibility','parents.json':'evidence','history.json':'reproducibility','output.log':'log','光谱与人类色名-材料交集.md':'derived'}
    save(D/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=k,retention='important') for n,k in roles.items()]))
    c.submit(s['run'],D/'archive-files.json','completed','已按同学名、同羽区核对人类色名与实物光谱资料。保留未匹配类、照片与标本标识。')
    a=c.request('/runs/'+s['run']+'/receipt?verify=true');want={n:file_sha(D/n) for n in roles};assert a['readback_verified'] and not a['missing_core_roles'] and {i['name']:i['sha256'] for i in a['artifacts']}==want
    with ThreadPoolExecutor(max_workers=3) as ex:done=dict(zip([i['name'] for i in a['artifacts']],ex.map(lambda i:verify(c,D,i),a['artifacts'])))
    assert done==want;save(D/'readback.json',done);dup=next(x for x in c.preflight(read(D/'protocol.json'))['matches'] if x['run_id']==s['run'])
    assert any(x['id']==s['run'] for x in c.request('/runs?'+urlencode(dict(method=METHOD,limit=8)))['items'])
    ack=dict(run=s['run'],receipt=a['receipt_sha256'],review=a['evidence_status'],missing=a['missing_core_roles'],artifacts=len(done),duplicate=dup);save(D/'closeout.json',ack)
    from close_flower_name_path import memo
    f=D/'光谱与人类色名-材料交集.md';memo(3157,'实物标本光谱与人类照片色词的精确匹配容量',f.read_text(encoding='utf8').split('\n',1)[1]+f"\n运行 bird_photo_spectrum_join.py prepare / run / archive；逐行对照两个父运行，源文件版本按正式回执复核。此轮无 GPU 临时产物。\n\n[两来源交集](../../../{f.relative_to(ROOT).as_posix()})",ack)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='run':run()
    elif sys.argv[1]=='archive':archive(sys.argv[2])
