"""P4509 material worklist only. No model, no lookup of new species' answers."""
from p4509_field import *
from collections import Counter,defaultdict
import csv,json
P=BASE9/'review'
SOURCE={'p4497/pool/local/cases.csv':'f88b53d8ff5ee0a5a61eda2ed75d758c2960d9cd75b722cdafb9ad970f6bdff6',
'p4476/inventory/local/pool.json':'b3f3ffa08d6a93dba02d337eda5990f53afc5f97e158b2b36d9e9d04eb958909',
'plant_part_color_material_v1/organ-observations.jsonl':'8450bb2090c0f374ce8607e84b08f7a02f0effaa3c96c3f5ac7befb07441afff'}
def build():
    sources=[BASE9.parent/k for k in SOURCE]
    for f,sha in zip(sources,SOURCE.values()):need(file_sha(f)==sha,'input')
    with sources[0].open(encoding='utf-8-sig') as f:rows=[v for v in csv.DictReader(f) if v['priorFamily']=='False' and v['in96']=='False']
    candidates={v['case']:v for v in rows}
    pool={v['code']:v for v in read(sources[1]) if v['code'] in candidates}
    need(len(pool)==len(candidates)==len(rows)==52,'eligibility')
    genera=Counter((v['family'],v['genus']) for v in rows)
    counts=Counter((v['family'],v['genus'],v['flower']) for v in rows)
    named=Counter(n for v in pool.values() for n in set(v['syn']))
    matching=defaultdict(list)
    for v in map(json.loads,sources[-1].read_text(encoding='utf-8-sig').splitlines()):
        matching[v['taxon']].append(v)
    work=[];output={}
    for code,r in candidates.items():
        a=pool[code]
        need(a['new'] and not a['seen'] and all(r[k]==a[k] for k in ['taxon','common','family','genus','flower','fruit']),'join')
        tax=a['taxon'];key=(a['family'],a['genus']);vs=matching[tax]
        fields={k:sorted(set(v['label'] for v in vs if v['organ']==k)) for k in ['flower','fruit']}
        extra=[v for v in vs if v['organ']=='fruit']
        conf=[v for v in a['syn'] if named[v]>1]
        row=dict(code=code,taxon=tax,common=r['common'],family=key[0],genus=key[1],genusSize=genera[key],
            sameFlower=counts[key+(r['flower'],)],flower=r['flower'],sources='|'.join(sorted(a['flower_sources'])),
            fruit=r['fruit'],historicalFruitRows=len(extra),historicalFlowerRows=len([v for v in vs if v['organ']=='flower']),
            aliasConflicts=len(conf),admitted=False)
        work.append(row)
        output[code]=dict(aliases=a['syn'],collisions=conf,provenance=a['raw'],flower=a['flower_sources'],fruit=a['fruit_sources'],
                          historicalFields=fields,rows=vs)
    work.sort(key=lambda v:(-v['sameFlower'],-v['genusSize'],v['flower']=='white',v['family'],v['taxon']))
    stats=dict(n=len(work),families=len(set(v['family'] for v in work)),counts=dict(Counter(v['flower'] for v in work)),
        potentialGenera=sum(n>=2 for n in genera.values()),pairedSameColor=sum(n>=2 for n in counts.values()),
        tripleSameColor=sum(n>=3 for n in counts.values()),collisions=sum(bool(v['aliasConflicts']) for v in work),
        withHarvest=sum(bool(v['historicalFruitRows']) for v in work),withBloom=sum(bool(v['historicalFlowerRows']) for v in work),admitted=0)
    return stats,work,output
if __name__=='__main__':
    quota(P);P.mkdir(exist_ok=True)
    protocol=dict(phase=4509,inputs=SOURCE,code=file_sha(Path(__file__)),scope=SCOPE9,
        method='P4497 already ruled out admission. Generate a reference worklist. Exact join to local AusTraits observation rows including excluded observations. Never accept maturity or independent corroboration from a field without review. Historical names and family exposure through P4497 only. No prompts, no model, no admission, no center.')
    b.host.freeze(P/'plan.json',protocol)
    need(read(P/'plan.json')==protocol,'plan')
    z,w,refs=build()
    for name,obj in [('summary.json',z),('evidence.json',refs)]:
        if not (P/name).exists():save(P/name,obj)
        need(read(P/name)==obj,'readback')
    src.write_csv(P/'review.csv',w)
    if not (P/'index.json').exists():save(P/'index.json',dict(end=parent.now(),files=src.inventory(P)))
    need(read(P/'index.json')['files']==src.inventory(P),'manifest')
    print(z,flush=True)
