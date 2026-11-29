"""Frozen independent fresh-cut observations versus previously archived apple accessions."""
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from urllib.parse import urlencode
import sys

from apple_flesh_material import OUT as PARENT, Client, checked_dir, read, save, rows, digest, file_sha, validate_plan

OUT=PARENT.parent/'apple_cut_time_v1'
TITLE='独立果园鲜切零时点的苹果果肉实测能补齐哪些同品种颜色证据'
METHOD='apple-flesh-cut-time-observation-bridge.v1'
WHY='补上独立果园、切开时点和有作者署名的人评色类三个观测条件，以旧馆藏的逐份证据鉴别品种与收藏环境；仪器读数、褐变指数和实名匹配各自记账。'
SOURCES={'China':'https://doi.org/10.1111/ijfs.15575','Italy':'https://doi.org/10.3390/foods10010186','Spain':'https://doi.org/10.17660/ActaHortic.2023.1362.64'}
RULES=dict(frame='All named fruit in three published studies and any directly linked, authors’ public data on the same Spanish experiments, with explicit batch/year/germplasm conditions. Related trials reported as such, not automatically merged. Reuse previously archived United States/UK accession evidence only. No fishing additional varieties or scanning frozen model splits.',
    observation='Recognise literal single basic names assigned by authors at the freshly cut timepoint to mature edible flesh. No converting CIELAB, RGB, browned, skin, under-skin, grades or darker/lighter into colour words. Keep identity, picking/stored, slice site, named observations and author labels separated. Count each independently acquired cohort once.',
    identity='Exact normalized full cultivar names first, then already source-documented synonyms. No collapsing sports, LVs, commercial brands or codes to their parents. If ambiguous show all options. A distinct genotype is not necessarily a distinct unrelated lineage. Require two neutral real names, same use and two independent matching comparable fruit observations, retain state and pedigree missing.',
    gate='24 independent disjoint within-use contrasting pairs in two sets of 12. Strict per-item provenance. Report bounds on published samples vs inaccessible ones. Never call absence of a published individual matrix zero measured fruits, and do not equate pre/post colour changes with original colour. Material only. No Qwen prompts, generated answers or neuron measurement in this run.',
    independence='Unit is cultivar lineage, not a fruit, timepoint, clone, accession copy or photograph. Capture provenance per derived field, exact sample count and alias status; distinguish direct independent labels from metadata. Declare Fang 23/8+15 and Serra 14 and Spanish abstract size as exposed.')
QUESTION='Which named mature apple cultivars have independently observed fresh-cut flesh colours that can support disjoint same-use contrasts?'

def register(token):
    checked_dir(OUT,70*2**20,operation=TITLE)
    c=Client(token_file=token)
    parent=read(PARENT/'closeout.json')
    rr=c.request('/runs/'+parent['run']+'/receipt?verify=true')
    assert rr['readback_verified'] and rr['receipt_sha256']==parent['receipt']
    if (OUT/'registration.json').exists():
        rid=read(OUT/'registration.json')['id']
        assert c.request('/runs/'+rid)['plan']['entrypoint_sha256']==file_sha(Path(__file__))
        return print(rid)
    history=[]
    for field,term in [('method',METHOD)]+[('q',x) for x in ['果肉','鲜切零时点','褐变','Jonagold','FRTFLSHCOL','鲜切','同品种','fruit flesh']]:
        r=c.request('/runs?'+urlencode({field:term,'limit':100}))
        history.append(dict(field=field,term=term,total=r['total'],items=[(e['id'],e['plan']['title']) for e in r['items']]))
    save(OUT/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=history,previous=read(PARENT/'next-history.json'),receipt=parent['receipt'],parent=parent['run'],new_validation=WHY))
    assert history[0]['total']==0
    frame=dict(sources=SOURCES,criteria=RULES,prev=parent['receipt'],known='Published author categories for 23, 14 named T0-series, Spanish abstract of 143 entries/104 genotypes; no blind or independent model material claimed.')
    save(OUT/'frame.json',frame)
    rows(OUT/'questions.jsonl',[dict(case_id='orchards/fresh-cut',question=QUESTION)])
    old=read(PARENT/'protocol.json')
    sha=file_sha(Path(__file__));q=file_sha(OUT/'questions.jsonl')
    p=old|dict(title=TITLE,objective=WHY,principle=RULES['observation'],hypothesis='独立果园的切开即刻基本色和旧馆藏逐份证据能提供同品种的中性双名、同用异色对。',alternatives='品种名、仪器指标或收藏记录都可能相同，却缺同部位时点或人评基本色。',criteria=RULES['gate'],entrypoint_sha256=sha,
       dataset=old['dataset']|dict(id=METHOD,content_sha256=q,split_manifest_sha256=file_sha(OUT/'frame.json'),exposure=frame['known']),
       acquisition=old['acquisition']|dict(model_id='Independent T0 fresh-cut observations (CPU only)',model_snapshot=digest(frame),inputs_sha256=q,code_sha256=sha,seed=3247),
       analysis=old['analysis']|dict(method_version=METHOD,code_sha256=sha,scoring_sha256=digest(RULES),selection=RULES))
    validate_plan(p);save(OUT/'protocol.json',p);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert all('same_analysis_key' not in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'apple-cut-time-'+digest(p)[:18],'new_acquisition',WHY)
    save(OUT/'registration.json',reg);copyfile(Path(__file__),OUT/'test.py');print(reg['id'],flush=True)
if __name__=='__main__':
    register(sys.argv[1])
