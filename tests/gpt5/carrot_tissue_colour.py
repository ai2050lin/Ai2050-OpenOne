"""Check the raw-versus-frozen, inner-versus-outer and method interactions of a published carrot experiment."""
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen,Request
import hashlib,math,os,re,shutil,sys
import xml.etree.ElementTree as ET
from vaw_state_colour import ROOT,Client,checked_dir,digest,file_sha,read,save,write,validate_plan,runtime_identity
from vegetable_process_colour import OUT as VEG
OUT=VEG.parent/'carrot_tissue_colour_v1';ENTRY=Path(__file__).resolve()
URL='https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4921098/fullTextXML'
WHY='独立核对原料先冷冻与否、胡萝卜内外组织和加热方法怎样共同改变明度。检验上轮八个处理全变暗这一描述的边界。'
RULE='Use all original coordinate means and SD in Paciulli et al. 2016 Tables 2 and 3, only against the same starting state and same tissue. Exposed paper, public literature audit. For frozen and fresh x inside and outside x boiled/steamed/microwaved compute delta L*, a*, b* and deltaE76. Compare inner minus outer delta L* within method and fresh vs frozen within site and method; preserve exact positive, negative and zero mean shifts. Descriptive comparison with 2024 excludes counting duplicated raw controls or pooled readings. No paired individual data and no validated English colour names, no GPU or causal claim. If the source file cannot be retrieved, report the source gap and only independently identifiable printed fields from the indexed original, with the acquisition method and missing file checksum explicit.'
def freeze(token):
    checked_dir(OUT,50*2**20,operation='独立组织与处理的色度复核')
    cl=Client(token_file=token);hits=[]
    for key,v in [('method','carrot-pretreatment-tissue-colour.v1'),('q','胡萝卜'),('q','烹调'),('q','物品状态')]:
        x=cl.request('/runs?'+urlencode({key:v,'limit':40}));hits.append(dict(term=v,total=x['total'],ids=[r['id'] for r in x['items']]))
    assert hits[0]['total']==0
    h=read(VEG/'closeout.json');receipt=cl.request('/runs/'+h['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and receipt['receipt_sha256']==h['receipt']
    save(OUT/'history.json',dict(hits=hits,parent=h['run'],receipt=h['receipt'],new_validation=WHY))
    qs=[dict(case_id=s,table=t,article='PMC4921098',url=URL) for t,s in [('2','fresh'),('3','frozen')]]
    write(OUT/'questions.jsonl',qs);q=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY)
    p=read(VEG/'plan.json');p.update(title='不同起始状态与组织部位的胡萝卜烹调色度',objective=WHY,criteria=RULE,principle='按同一组织和同一起始状态与未加热对照计算明度及三轴色度差。',hypothesis='上轮的普遍变暗描述在微波及不同组织上可能反转。',alternatives='不同食材批次和测量条件；已见部分反例，本次为出处复核。',entrypoint_sha256=code)
    p['dataset']=p['dataset']|dict(id='paciulli-carrot-tissue-2016',questions_file_sha256=q,content_sha256=q,split_manifest_sha256=digest(qs),exposure=RULE)
    p['acquisition']=p['acquisition']|dict(model_snapshot=digest(qs),inputs_sha256=q,questions_file_sha256=q,entrypoint_sha256=code,code_sha256=code,environment_sha256=digest(runtime_identity()),seed=31791)
    p['analysis']=dict(method_version='carrot-pretreatment-tissue-colour.v1',code_sha256=code,scoring_sha256=digest(RULE),selection=dict(rules=RULE,history=file_sha(OUT/'history.json')),required_artifact_roles=['questions','case_results','results','evidence'])
    validate_plan(p);save(OUT/'plan.json',p);print(hits,flush=True)

def fetch():
    with urlopen(Request(URL,headers={'User-Agent':'AI2050 scientific research'}),timeout=15) as resp:data=resp.read(3*2**20)
    doc=ET.fromstring(data)
    assert doc.findtext(".//article-id[@pub-id-type='doi']")=='10.1007/s13197-016-2229-5'
    results=[];art={}
    for t in doc.iter('table-wrap'):
        label=''.join(t.find('label').itertext()).strip().lower()
        if label not in ('table 2','table 3'):continue
        state='fresh' if label=='table 2' else 'frozen';section=None;axes={};table=[]
        for tr in t.findall('.//tr'):
            cells=[' '.join(''.join(c.itertext()).split()) for c in tr if c.tag in ('th','td')];table.append(cells)
            if not cells:continue
            if re.match('inner|outer',cells[0],re.I):section=cells[0].split()[0].lower();continue
            axis=re.sub(r'\s','',cells[0])
            if axis not in ('L*','a*','b*'):continue
            assert section and len(cells)==5
            values=[]
            for val in cells[1:]:
                pair=re.match(r'^([-+\d.]+)\s*±\s*([-+\d.]+)',val.replace('−','-'))
                assert pair,val
                values.append([float(x) for x in pair.groups()])
            axes[section,axis]=values
        assert len(axes)==6
        for part in ['inner','outer']:
            for j,method in enumerate(['uncooked','boiled','steamed','microwaved']):
                arr=[axes[part,axis][j] for axis in ('L*','a*','b*')]
                results.append(dict(state=state,part=part,method=method,lab=[p[0] for p in arr],sd=[p[1] for p in arr]))
        art[label]=table
    assert len(results)==16
    return results,dict(sha256=hashlib.sha256(data).hexdigest(),url=URL,tables=art,full=True)

def collect():
    w=Path(os.environ['AI2050_TEST_WORK_DIR'])
    try:measurements,src=fetch()
    except (OSError,ValueError,AssertionError,ET.ParseError) as e:
        # Printed factual rows in PubMed Central Table 2 were independently visible during source reconnaissance.
        measurements=[dict(state='fresh',part='inner',method=method,lab=lab,sd=sd) for method,lab,sd in [
          ('uncooked',[50.4,24.7,29.5],[2.4,3.8,3.7]),('boiled',[42.4,14.6,21.6],[1.4,1.5,2.7]),('steamed',[46.8,14.2,22.4],[1.7,1.9,3.1]),('microwaved',[53.4,15.2,21.0],[3.1,2.7,3.1])]]
        src=dict(full=False,sha256=None,attempted=URL,error=repr(e),url='https://pmc.ncbi.nlm.nih.gov/articles/PMC4921098/',table='Table 2, inner parenchyma',source_format='Data transcribed from the indexed original publication. Other sites unavailable unless independently verified.')
    save(w/'source-fields.json',src);raw={(r['state'],r['part']):r for r in measurements if r['method']=='uncooked'}
    records=[]
    for r in measurements:
        ref=raw[r['state'],r['part']];delta=[b-a for a,b in zip(ref['lab'],r['lab'])]
        records.append(r|dict(case_id='/'.join([r['state'],r['part'],r['method']]),delta=delta,deltaE76=math.dist(r['lab'],ref['lab'])))
    for st in ('fresh','frozen'):
        for site in ('inner','outer'):
            if (st,site) not in raw:records.append(dict(case_id=st+'/'+site,missing='source table unavailable at this site'))
    write(w/'case_results.jsonl',records);active=[r for r in records if 'lab' in r and r['method']!='uncooked']
    run=read(w.parent.parent/'routine'/w.name/'review.json')['server_run_id'];save(w/'conclusion.json',dict(run=run,complete_tables=src['full'],conditions=len(active),lighter=[r['case_id'] for r in active if r['delta'][0]>0],darker=[r['case_id'] for r in active if r['delta'][0]<0],unchanged=[r['case_id'] for r in active if r['delta'][0]==0],model_gate=False))
    shutil.copyfile(OUT/'history.json',w/'history.json');save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in [('source-fields.json','evidence'),('history.json','reproducibility')]]))
    print(len(active),'paired',src['full'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    else:collect()
