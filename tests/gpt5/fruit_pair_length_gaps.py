"""Name the missing member of each fruit-colour material stratum without viewing model answers."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import shutil
from urllib.parse import urlencode
import networkx as nx
import fruit_family_pair_search as source
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

OUT=source.OUT.parent/'fruit_pair_length_gaps_v1'
METHOD='unseen-fruit-genus-stratum-gaps.v1'
RUN='unseen-fruit-genus-stratum-gaps-v1'
RULE='Only the archived 35 unmeasured genera and their vetted aliases. Require opposite membership in listed red. Nested family, then equal number of listed colours, then both-name word counts, then common token lengths in both frames, then additionally Latin token lengths. Alternative order adds Latin token lengths first. For every strict single-sided stratum specify the absent sign, palette size, exact name lengths and anchors. Closest pairs retain the actual positive length mismatches; they are excluded from true matches. Exact graph matching counts disjoint genera.'


def calculate():
    opts=[r for r in lines(source.OUT/'case_results.jsonl') if not r['old']]
    keys=['family','palette','word_counts','common_tokens','latin_tokens']
    def signature(r):
        lengths=r['lengths']
        return (r['family'],len(r['colors']),tuple(x[1] for x in lengths),tuple(x[0] for x in lengths[:2]),tuple(x[0] for x in lengths[2:]))
    tiers={name:nx.Graph() for name in ('family','palette','words','common_first','latin_first','all')}
    near={}
    for a,b in combinations(opts,2):
        if a['genus']==b['genus'] or ('red' in a['colors'])==('red' in b['colors']):continue
        edge=tuple(sorted((a['genus'],b['genus'])));sa,sb=signature(a),signature(b)
        if sa[:1]!=sb[:1]:continue
        tiers['family'].add_edge(*edge)
        if sa[:2]!=sb[:2]:continue
        tiers['palette'].add_edge(*edge)
        if sa[:3]!=sb[:3]:continue
        tiers['words'].add_edge(*edge)
        dc=max(abs(x-y) for x,y in zip(sa[3],sb[3]));dl=max(abs(x-y) for x,y in zip(sa[4],sb[4]))
        if not dc:tiers['common_first'].add_edge(*edge)
        if not dl:tiers['latin_first'].add_edge(*edge)
        if not dc and not dl:tiers['all'].add_edge(*edge)
        if dc+dl and (edge not in near or dc+dl<near[edge]['distance']):
            near[edge]=dict(distance=dc+dl,max_common_token_difference=dc,max_latin_token_difference=dl,arms=[a,b])
    metrics={k:dict(edges=g.number_of_edges(),max_pairs=len(nx.max_weight_matching(g,maxcardinality=True))) for k,g in tiers.items()}
    assert metrics['all']['max_pairs']==read(source.OUT/'conclusion.json')['pairs']['new_new']['maximum']
    sides=defaultdict(lambda:defaultdict(list))
    for r in opts:sides[signature(r)]['listed' if 'red' in r['colors'] else 'absent'].append(r)
    demands=[]
    for sig,sub in sorted(sides.items()):
        if len(sub)!=1:continue
        present,rows=next(iter(sub.items()))
        demands.append(dict(features=dict(zip(keys,sig)),needed='absent' if present=='listed' else 'listed',existing=rows))
    write_questions(OUT/'case_results.jsonl',demands)
    nearest=sorted(near.values(),key=lambda r:(r['distance'],r['arms'][0]['taxon'],r['arms'][1]['taxon']))
    save(OUT/'conclusion.json',dict(tiers=metrics,closest=nearest,new_genera=len({r['genus'] for r in opts}),
        single_sided_strata=len(demands),new_gpu_seconds=0,material_gate=metrics['all']['max_pairs']>=12))


def main():
    checked_dir(OUT,16*2**20,operation='独立属果色材料逐层配对缺口')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    receipt=cli.request('/runs/'+source.RUN+'/receipt?verify=true')
    assert receipt['receipt_sha256']==read(source.OUT/'readback.json')['receipt_sha256'] and receipt['readback_verified']
    files={r['name']:r['sha256'] for r in receipt['artifacts']}
    for n in ('questions.jsonl','protocol.json','case_results.jsonl','conclusion.json'):
        assert files[n]==file_sha(source.OUT/n)
    if not (OUT/'registration.json').exists():
        history={}
        for k,v in [('method',METHOD),('q','配对缺口'),('q','同科实物')]:
            r=cli.request('/runs?'+urlencode({k:v,'limit':100}))
            history[v]=dict(total=r['total'],ids=[j['id'] for j in r['items']])
        assert not history[METHOD]['total']
        save(OUT/'centre-search.json',history)
        plan=read(source.OUT/'protocol.json')
        settings=dict(rule=RULE,parent=receipt['receipt_sha256'],options_sha=files['case_results.jsonl'])
        plan.update(title='新属果色对照的逐条件容量与待补名称长度',objective=RULE,hypothesis='Common and Latin token counts can constrain different available pairs.',
            principle='Enumerate both filter orders and use maximum disjoint genus matching without any generated answer.',
            criteria='Only simultaneous four-panel exact matches count toward the original 12-pair requirement.',
            analysis=dict(method_version=METHOD,selection=settings,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(settings),required_artifact_roles=['questions','case_results','protocol','results','script','reproducibility','log']))
        validate_plan(plan);chk=cli.preflight(plan)
        assert any(m['run_id']==source.RUN and 'same_acquisition_key' in m['reasons'] for m in chk['matches'])
        save(OUT/'preflight.json',chk);save(OUT/'protocol.json',plan)
        save(OUT/'registration.json',cli.start(chk,RUN,'analysis_only','只读既有植物资料，为缺口确定属、名称长度和待补色侧。',source.RUN))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    calculate()
    shutil.copyfile(source.OUT/'questions.jsonl',OUT/'questions.jsonl');shutil.copyfile(__file__,OUT/Path(__file__).name)
    (OUT/'runtime.log').write_text('All distinct unmeasured genus combinations compared. No model output used.\n',encoding='utf8')
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results',
           Path(__file__).name:'script','preflight.json':'reproducibility','registration.json':'reproducibility','centre-search.json':'reproducibility','runtime.log':'log'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items()]))
    out=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','逐条件缺口已复算。')
    readback(center,OUT,RUN,out)
    print(read(OUT/'conclusion.json')['tiers'],out['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
