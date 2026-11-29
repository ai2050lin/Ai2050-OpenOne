"""Extract paired body-part-specific CIELAB measurements from two original controlled cooking studies."""
from pathlib import Path
import json,math,os,re,shutil,sys
from vaw_state_colour import OUT as PHOTO,ROOT,Client,checked_dir,digest,file_sha,read,save,write,validate_plan,runtime_identity
sys.path.insert(0,str(ROOT/'tests/gpt5_temp'))
import vegetable_process_sources as source
OUT=source.OUT;ENTRY=Path(__file__).resolve()
METHOD='vegetable-thermal-colour-reference.v1'
RULE=dict(source='Two named original food experiments, preselected after public literature reconnaissance, not blind: Miglio et al. (2008), Table 1 and the vegetable lentil soup work (2024, PMC11311475), Table 3. Retrieve verified numeric means and reported SD for all raw and cooked L*, a*, b* cells in those tables. Record the publication ID, table, body part, method, n convention, actual source hash, failed retrievals and missing. Do not equate technical replicates to independent vegetables or reuse a raw value as an independent replicate. Samples change by assigned processing; same individual piece pre/post need not be tracked. The papers and VAW use different specimens; overlap of species is not a specimen match.',
  score='For each vegetable, site and paper pair each cooked mean with its own raw mean. Record delta L*, a*, b* and Euclidean norm DeltaE76 of the difference of means. Distinguish the norm of a mean shift from the mean of replicate DeltaE. Compare changes by site within the same intervention, and direction across the two papers only for the same vegetable, with condition/site differences explicit. Count how often a simple descriptive prediction (cooked is darker, delta L*<0) fails. Do not infer an eleven-colour word or its change from a positive DeltaE or a sign. Pre-existing exposure, aggregate measurements, missing distributions of human naming responses; no p values reconstructed.',
  gate='A model state-to-basic-word study needs named human colour responses at both states or a separately validated colour-name mapping matched to illuminant, observer and viewing conditions. In addition need at least 12 distinct identity families per panel and independent family splits. Otherwise no GPU and no colour circuit claim. Continuous lightness changes may separately motivate a prospective experiment with an actual holdout paper.')

def freeze():
    checked_dir(OUT,100*2**20,operation='实物色度实验')
    h=read(OUT/'history.json');assert not h['hits'][0]['total']
    qs=[dict(case_id=y,doi='10.1021/jf072304b' if y=='2008' else 'PMC11311475',urls=v,table='1' if y=='2008' else '3') for y,v in source.URLS.items()]
    write(OUT/'questions.jsonl',qs);q=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY);cfg=dict(rules=RULE,read_source=file_sha(Path(source.__file__)),history=file_sha(OUT/'history.json'))
    p=read(PHOTO/'plan.json')|dict(title='受控烹调前后的真实蔬菜色度变化与颜色词对照容量',objective=h['new'],principle=RULE['score'],hypothesis='在两套原始实验中，给定食材后热处理的颜色坐标改变可逐部位复算。',alternatives=RULE['source'],criteria=RULE['gate'],entrypoint_sha256=code,
       dataset=dict(id='controlled-food-lab-2008-2024',revision='1',case_count=2,questions_file_sha256=q,content_sha256=q,split_manifest_sha256=digest(qs),exposure=RULE['source']),
       acquisition=dict(model_id='Published surface colour measurements (CPU)',model_snapshot=digest(qs),tokenizer_sha256=digest(['L*','a*','b*']),inputs_sha256=q,questions_file_sha256=q,entrypoint_sha256=code,code_sha256=code,environment_sha256=digest(runtime_identity()),seed=3179,precision='published means and SD; float64 derived differences',generation=dict(script_args=['collect'],model_forward=False),capture=dict(layers=['physical measurement'],readouts=['CIELAB surface mean'],boundary='reported site and original treatment')),
       analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=cfg,required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'plan.json',p)

def stats(token):
    ns=re.findall(r'[-+]?\d+(?:\.\d+)?',token.replace('−','-'))
    if len(ns)<2:raise ValueError('missing mean/SD')
    return list(map(float,ns[:2]))

def from_pdf(table):
    rows=table['rows'];assert len(rows)==9;blocks=[]
    for j,(name,sites) in enumerate([('carrot',['inside cut','outside']),('courgette',['inside cut','outside']),('broccoli',['florets','stems'])]):
        axes={}
        for line,key in zip(rows[3*j:3*j+3],('L','a','b')):
            assert line.lstrip().startswith(key)
            ns=[float(v) for v in re.findall(r'[-+]?\d+(?:\.\d+)?',line.replace('−','-'))]
            assert len(ns)==16,(name,key,len(ns))
            axes[key]=list(zip(ns[::2],ns[1::2]))
        for i,site in enumerate(sites):
            for k,method in enumerate(('raw','boiled','steamed','fried')):
                blocks.append(dict(year='2008',name=name,site=site,method=method,lab=[axes[axis][4*i+k][0] for axis in ('L','a','b')],sd=[axes[axis][4*i+k][1] for axis in ('L','a','b')],readings_per_reported_cell=15))
    return blocks

def from_xml(table):
    rows=table['rows'];out=[];name=None
    for row in rows:
        values=[v for v,_ in row]
        if values[0].strip().lower() in ('pumpkins','carrots'):
            name=values.pop(0).lower().rstrip('s')
        if not name or values[0].strip() not in ('Raw','TC','PC','SV','CV'):continue
        method=values[0].strip().lower();pairs=[stats(values[j]) for j in (3,1,2)]
        out.append(dict(year='2024',name=name,site='top of cut piece',method=method,lab=[v[0] for v in pairs],sd=[v[1] for v in pairs],readings_per_reported_cell=8))
    assert len(out)==10
    return out

def collect():
    w=Path(os.environ['AI2050_TEST_WORK_DIR']);p=read(OUT/'plan.json')
    assert file_sha(Path(source.__file__))==p['analysis']['selection']['read_source']
    source.collect();sources=read(OUT/'source-fields.json');measurements=[];missing={}
    for y,fn in [('2008',from_pdf),('2024',from_xml)]:
        if 'table' not in sources[y]:missing[y]=sources[y]['missing'];continue
        try:measurements+=fn(sources[y]['table'])
        except (ValueError,IndexError,AssertionError) as e:missing[y]='numeric field layout not confirmed: '+repr(e)
    raw={(v['year'],v['name'],v['site']):v for v in measurements if v['method']=='raw'}
    records=[]
    for v in measurements:
        b=raw[v['year'],v['name'],v['site']];d=[a-z for a,z in zip(v['lab'],b['lab'])]
        records.append(v|dict(case_id='/'.join(v[k] for k in ('year','name','site','method')),delta=d,deltaE76=math.sqrt(sum(z*z for z in d)),human_basic_colour=None))
    for y,reason in missing.items():records.append(dict(case_id=y,missing=reason))
    write(w/'case_results.jsonl',records)
    cooked=[v for v in records if v.get('method') and v['method']!='raw']
    run=read(w.parent.parent/'routine'/w.name/'review.json')['server_run_id']
    save(w/'conclusion.json',dict(run=run,names=sorted({v['name'] for v in measurements}),sites=len(raw),fields=len(measurements),contrasts=len(cooked),darker=sum(v['delta'][0]<0 for v in cooked),lighter=sum(v['delta'][0]>0 for v in cooked),missing=missing,model_gate=False,model_forwards=0))
    for n in ('history.json','source-fields.json'):shutil.copyfile(OUT/n,w/n)
    shutil.copyfile(Path(source.__file__),w/'vegetable_process_sources.py')
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in [('history.json','reproducibility'),('source-fields.json','evidence'),('vegetable_process_sources.py','reproducibility')]]))
    print(len(cooked),'paired conditions',missing,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:collect()
