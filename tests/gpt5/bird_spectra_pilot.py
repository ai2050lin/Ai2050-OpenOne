"""Freeze a physical prediction of an independent specimen's normalised, visible-band reflectance."""
from pathlib import Path
from urllib.parse import quote
import hashlib
import requests
import sys
from bird_spectra_source import OUT,ROOT,REPO,METHOD,Client,checked_dir,read,save,digest,file_sha
from bird_part_material import write_lines,runtime_identity,validate_plan

ENTRY=Path(__file__).resolve()
D=OUT/'gomez'
RULE=dict(
    scope='First physical pilot is the original Gomez forest-bird study, chosen for its named research protocol and ecological diversity, before reading measurements. Do not combine workbooks or sources. Respect MIT notice, specimen credits and original data citations. Use all valid rows in the version-locked Gomez file.',
    observation='Measure reflectance from 400 through 700 nm at the available 2-nm bins. Keep its original units (percent under archive definition); report input range, missing and excluded material, duplicate spectra and worksheet layout. No imputation of absent wavelength bins. Reject rows outside [0,105] percent or nonfinite. Primary normalized curve is R/sum(R), positive sum required; report unnormalised RMSE separately. Without a named sex group or an explicit individual identifier count missing. Distinguish catalogued voucher and research-source local individual IDs. Average repeat scans of the same source, species, sex, individual and physical patch before judging sample size. Keep original measurements and all identifiers; do not treat a scan number as another bird. If the metadata cannot resolve independent birds, report capacity only.',
    controls='Within each species x explicitly recorded sex (age recorded if available; no age claim when absent), use the source individual ID or unambiguous voucher to leave one whole individual out across ALL its patches. Unknown sex excluded from primary. Require >=2 other individuals of that species/sex/patch and one other distinct patch measured in the test individual. Each individual/patch counts once. Fit four predictors from the remaining birds only: (1) all other species same patch and sex with >=2 other species; (2) species/sex pooled over other individuals and measured patches; (3) species/sex/correct patch; (4) same species/sex, different patch chosen by fixed hash from competing patches represented on this individual with >=2 other same-species individuals. Equal-weight individuals/patch within predictors, equal-weight species when pooling other-species controls. No fitting on held individual. Denominator requires every baseline. Compare mean squared error of unit-area spectra; archive absolute %reflectance RMSE. Average first within test individual, then species, then genus. Cluster bootstrap at genus with seed 3156, 10000 draws, 99% intervals.',
    gate='Primary claim only for this instrument source if >=24 disjoint scientific genera scored and correct-patch predictor beats EACH of other-species same-patch, own-species pooled, wrong-patch with mean loss reduction >0 and 99% lower >0, and >half genera in expected direction. Report count of specimens, species and genera, not just spectra. Scores do not identify an English basic colour, ultraviolet perception or any LLM neuron; later validation with independent observer labels and research groups is separate. Retain counterexamples regardless. Do not load Qwen for this external physical pilot.')

def register(token):
    checked_dir(D,600*2**20,operation='冻结羽色跨独立标本光谱预测')
    tree=read(OUT/'source-tree.json');file=next(f for f in tree['files'] if '/Gomez_' in f['path'])
    search=read(OUT/'search.json');assert search[0]['total']==0
    c=Client(token_file=token);previous=read(OUT.parent/'bird_part_material_v1/closeout.json');ack=c.request('/runs/'+previous['run']+'/receipt?verify=true')
    assert ack['receipt_sha256']==previous['receipt'] and not ack['missing_core_roles']
    save(D/'parents.json',dict(search=search,commit=tree['commit'],file=file,parent=previous,files=tree['files']))
    q=D/'questions.jsonl';write_lines(q,[dict(id=file['path'],question='Predict a separate individual of the same species and sex at the same physical patch.',source=tree['url'])])
    data=digest([tree['commit'],file['git_blob']]);code=file_sha(ENTRY)
    plan=dict(schema='research_test_plan.v1',kind='real',title='同一物种、性别和羽区能否预测另一标本的可见反射光谱：Gomez 原始测量',
        objective='在没有测试个体数据参与均值拟合的情况下，检验鸟种身份与身体部位是否共同决定新的个体的光谱形状。',
        hypothesis='同种同性别同部位的其他个体能比同类全身、异种同部位和错部位更准确预测新标本的标准化光谱。',
        alternatives='光度、同个体重复扫描、物种或羽区单项先验、同一研究组测量方式。',principle=RULE['controls'],criteria=RULE['gate'],
        domains=['KN'],family_ids=['real-object-color','bird-visible-part','physical-spectrum'],entrypoint_sha256=code,
        dataset=dict(id='BirdColorBase-Gomez-visible',revision=tree['commit'],case_count=1,content_sha256=file_sha(q),split_manifest_sha256=digest(RULE),exposure='Original published workbook; specimen predictions and all internal results unopened.'),
        acquisition=dict(model_id='BirdColorBase calibrated spectrophotometry (CPU)',model_snapshot=data,tokenizer_sha256=digest('400-700 nm original bin definitions'),inputs_sha256=data,code_sha256=code,environment_sha256=digest(runtime_identity()),precision='Author measurements, float64 for scoring',seed=3156,generation=dict(model_forward=False),capture=dict(layers=['external spectrum'],readouts=['target specimen visible reflectance'],boundary='independent source individual and measured patch')),
        analysis=dict(method_version=METHOD,selection=RULE|dict(tree=tree['url'],workbook=file,parent=previous['run']),code_sha256=code,scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);pf=c.preflight(plan);save(D/'protocol.json',plan);save(D/'preflight.json',pf)
    reg=c.start(pf,'bird-spectrum-gomez-'+digest(plan)[:20],'new_acquisition','复用鸟类身份与部位的研究问题，首次用实际标本连续反射光谱、整只个体留出和错部位负对照；不把照片色词当作仪器测量。')
    save(D/'registration.json',reg);print('registered',reg['id'])

def get_source():
    checked_dir(D,600*2**20,operation='读取作者提供的标本反射光谱')
    assert read(D/'registration.json')['state']=='running'
    par=read(D/'parents.json');records={}
    for f in [par['file']]+[i for i in par['files'] if i['path'] in ('README.md','LICENSE')]:
        url='https://raw.githubusercontent.com/'+REPO+'/'+par['commit']+'/'+quote(f['path'])
        p=D/Path(f['path']).name
        with requests.get(url,stream=True,timeout=(15,55)) as r:
            r.raise_for_status()
            with p.open('wb') as o:
                for b in r.iter_content(1024**2):o.write(b)
        size=p.stat().st_size;h=hashlib.sha1(f'blob {size}\0'.encode())
        with p.open('rb') as i:
            while b:=i.read(2**20):h.update(b)
        assert h.hexdigest()==f['git_blob']
        records[p.name]=dict(sha=file_sha(p),git_blob=f['git_blob'],size=size,url=url)
    save(D/'source.json',records);print([(n,r['size']) for n,r in records.items()],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='source':get_source()
