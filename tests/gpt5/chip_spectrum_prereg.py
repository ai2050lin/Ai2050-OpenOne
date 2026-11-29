"""Register a real colour-chip study with separate observers, hue series and spectral source."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote,urlencode
import subprocess
import sys
import requests
from bird_part_material import Client,ROOT,checked_dir,digest,file_sha,read,save,runtime_identity,validate_plan,write_lines
from bird_multisource_inventory import D as BIRDS

D=ROOT/'tests/gpt5/result/chip_spectrum_naming_v1'
ENTRY=Path(__file__).resolve()
METHOD='munsell-glossy-human-English-spectral-bridge.v1'
UEF='https://cs.uef.fi/pub/color/spectra/mglossy_all/'
MIRROR='https://zenodo.org/records/3269918/files/'
REPO='https://github.com/languageMIT/color'
CANDIDATES=['Munsell_WCS_codes.csv','USColorChipLabels nov6 2014.csv','English_WCS.csv','README.md','allfigs.R']
RULE=dict(identity='Exact printed hue/value/chroma, corresponding glossy Munsell series, no nearest-chip joins, no simulated RGB or chart pixels; distinguish shared specification from same physical chip or proof of same illumination. Source UEF Orava, DOI 10.5281/zenodo.3269918. Human target from original MIT Gibson et al. 2017 English open task. Closed task marked separately. No invented responses: exclude blank, artificial black and white at I1/I2. Resolve coded category meanings only with author evidence, otherwise count as nominal codes. Keep other terms, ties, partial coverage and response conflicts. No identifying participant data in formal archive.',
    measure='Use native reflectance in 400..700nm at 1nm. Use a common scale from author documentation; retain raw values locally. Predictor X concatenates sqrt(R/mean(R)) across 301 bins divided by sqrt(301), with log(max(mean(R),1e-8)) as one extra coordinate. Squared Euclidean distance ranks donors. Three nearest other training chips, equally weighted means of their observed distributions. No tuning. Also calculate mean-reflectance-only nearest 3, overall train mean distribution, and an explicitly label-informed printed hue/value/chroma nearest-3 comparison, no reference answers for held chips allowed. Counterexamples for each.',
    split='Cross-fit all exact hues (numeric prefix plus hue sector) and anonymous speakers. For each held hue series, exclude ALL chips in that hue from training; sort speakers by SHA256 of chip-naming-3159|ID and divide in two near-equal halves. Use one half of observers and other hues for reference distributions and score the opposite half on all held-hue chips; swap roles. Do not treat repeats of people or chips as independent; ties/multiple labels per speaker-chip retained as within-person frequencies. Micro individual top-1 and multinomial Brier loss, equal chip then hue; report distances and all trials or non-identifying per-chip counts by fold. No lexical cue as model input in physical test.',
    gate='At least 12 evaluated hue series, 16 distinct observers overall (8 per half), at least 4 observed categories. Test whether spectrum-vs-global and spectrum-vs-brightness Brier improvement each exceeds 0.05 absolute and lower 99% paired whole-hue bootstrap (10000 draws seed 3159) >0 and >half hue groups improve. Report printed-notation method separately. Scope is within these manufactured chips, duplicated individuals across hue clusters still limit population inference; no neuron or material cause claim. Model behaviour on natural object identity is independent. Author data under indicated research conditions; share derived checks and retrieval recipe through private centre, retain original UEF spectrum and native local replay for research use.')

def register(token):
    checked_dir(D,70*2**20,operation='标准色样的原始论文、光谱和人类词汇研究查重')
    c=Client(token_file=token)
    hist=[]
    for k,s in [('method',METHOD),('q','Munsell'),('q','色样'),('q','人类色名'),('q','实物光谱')]:
        res=c.request('/runs?'+urlencode({k:s,'limit':20}));hist.append(dict(query=[k,s],total=res['total'],runs=[i['id'] for i in res['items']]))
    save(D/'history.json',hist);assert hist[0]['total']==0
    sha=subprocess.check_output(['git','-c','credential.helper=','ls-remote',REPO+'.git','refs/heads/master'],timeout=35,text=True).split()[0];assert len(sha)==40
    ids=dict(physical='10.5281/zenodo.3269918',authors='Joni Orava / Computational Spectral Imaging Research Group, University of Eastern Finland',human=REPO,commit=sha,protocol='10.1073/pnas.1619666114',bird_parent=read(BIRDS/'registration.json')['id'])
    save(D/'sources.json',ids)
    unit='Can reflectance measured for this specified glossy chip predict the word a separate English speaker gives it?'
    write_lines(D/'questions.jsonl',[dict(question=unit,source=ids['physical'],method='leave whole hue and speakers out',design=RULE)])
    key=digest(ids);code=file_sha(ENTRY)
    plan=dict(schema='research_test_plan.v1',kind='real',title='独立实验室的标准色样光谱能否预测另一组英语说话者的命名',objective='把标准实体色样的实测谱与另一来源的人类作答对齐，检验跨未见色相及说话者的命名预测。',hypothesis='保留谱形及整体反射量，对命名分布的预测在全局和亮度基线上各降低至少 0.05 的 Brier 误差。',alternatives='亮度、整体色词倾向、编号泄漏或同种色相近重复。',principle=RULE['measure'],criteria=RULE['gate'],domains=['KN'],family_ids=['real-object-color','standardized-color-chip'],entrypoint_sha256=code,
        dataset=dict(id='Gibson-English-and-Orava-glossy',revision=sha+'/3269918',case_count=1,content_sha256=file_sha(D/'questions.jsonl'),split_manifest_sha256=digest(RULE),exposure='Published protocol and names of input files inspected. No response or spectrum inspected before registration.'),
        acquisition=dict(model_id='UEF laboratory spectra and MIT observers (CPU)',model_snapshot=key,tokenizer_sha256=digest('anonymous English observer terms'),inputs_sha256=key,code_sha256=code,environment_sha256=digest(runtime_identity()),precision='native author spectra; float64 scoring',seed=3159,generation=dict(model_forward=False),capture=dict(layers=['external physical measures'],readouts=['observed English term distribution'],boundary='identical printed chip specification, held observer, held hue')),
        analysis=dict(method_version=METHOD,selection=RULE|ids,code_sha256=code,scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);pf=c.preflight(plan);save(D/'protocol.json',plan);save(D/'preflight.json',pf)
    run=c.start(pf,'chip-naming-'+digest(plan)[:20],'new_acquisition','首次用具规格的反射光谱与英语人群原始作答检验新色相及新说话者，和异个体鸟类材料分开。')
    save(D/'registration.json',run);print(run['id'],flush=True)

def fetch():
    assert read(D/'registration.json')['state']=='running' and read(D/'protocol.json')['entrypoint_sha256']==file_sha(ENTRY)
    src=read(D/'sources.json');base='https://raw.githubusercontent.com/languageMIT/color/'+src['commit']+'/'
    todo={n:[base+quote(n)] for n in CANDIDATES}
    for n in ('README.txt','names.xls','munsell380_780_1_glossy.mat.gz'):
        todo[n]=[UEF+n,MIRROR+n+'?download=1']
    def one(e):
        n,urls=e;issues=[]
        for url in urls:
            try:
                r=requests.get(url,timeout=(6,18));r.raise_for_status()
                if r.content.lstrip()[:14].lower().startswith((b'<html',b'<!doctype')):raise ValueError('HTML instead of source')
                p=D/'source'/n;p.write_bytes(r.content);return n,dict(url=url,sha256=file_sha(p),bytes=len(r.content))
            except (requests.RequestException,ValueError) as exc:issues.append(str(exc))
        return n,dict(missing=issues)
    (D/'source').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as ex:got=dict(ex.map(one,todo.items()))
    save(D/'source-hashes.json',got);print([(n,v.get('bytes'),v.get('missing')) for n,v in got.items()],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='fetch':fetch()
