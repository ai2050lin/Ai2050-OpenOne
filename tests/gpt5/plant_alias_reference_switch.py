"""Classify the direction of actual colour switches against the archived botanical references."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.stats import binomtest
import plant_answer_endpoint_stability as parent
from fruit_directory_completion import verify
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha,
    read, readback, save, validate_plan, write_questions,
)

OUT = parent.OUT.parent / 'plant_alias_reference_switch_v1'
RUN = 'plant-alias-reference-switch-v1'
METHOD = 'plant-alias-reference-switch.v1'
RULE = (
    'Open retrospective original 48 genera. Holding species, organ and frame fixed, classify all '
    '96 common/Latin pairs per organ as unchanged in/out, changed within/outside the reference '
    'set, or crossed into/out of it. No reference filtering by model score. Direct readout second '
    'outcome: largest centred first-step colour-group score inside the botanical set minus largest '
    'outside it. Flower and fruit assessed separately. Average the two frames per genus, retaining '
    'ties. For an organ-specific naming advantage require complete valid answers in all 96 pairs, '
    'absolute mean hit difference >=0.10, absolute mean margin shift >=0.75 with the same sign, '
    'at least 12 non-tied genera for both metrics and two-sided paired sign tests corrected across '
    'four tests (p*4<=0.05 for each). Report multi-label and singleton strata descriptively. Use '
    'inclusive archived botanical sets, not guaranteed typical or mature colour. Retain contrary '
    'examples, no new hidden-state inference, no GPU or lockbox. Link each new observation to '
    'the parent same-question native 3D replay by exact pair index and case IDs.')


def main():
    checked_dir(OUT,48*2**20,operation='原题换名的选色方向及资料对照')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    receipt=verify(cli,parent.OUT,parent.RUN,['case_results.jsonl','native-3d.html','questions.jsonl','conclusion.json','protocol.json'])
    spec=dict(rule=RULE,parent=receipt,colour_order=list(parent.parent.swap.previous.parent.layers.COLORS))
    if not (OUT/'registration.json').is_file():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0
        plan=read(parent.OUT/'protocol.json')
        plan.update(title='同株换名时实际回答向植物颜色参照集内或集外的切换',objective=RULE,
                    principle='Compare two names for the same species with fixed organ and frame, treating the genus as sampling unit.',
                    criteria=RULE,hypothesis='For some organs a name form may more often produce reference-supported colours.',
                    alternatives='Both distinct words may be admissible, common-colour priors, and botanical source sets may be incomplete.',
                    analysis=dict(method_version=METHOD,selection=spec,code_sha256=file_sha(Path(__file__)),
                                  scoring_sha256=digest(spec),required_artifact_roles=['questions','case_results','protocol','results','log','script','reproducibility']))
        validate_plan(plan)
        check=cli.preflight(plan)
        assert any(t['run_id']==parent.RUN and 'same_acquisition_key' in t['reasons'] for t in check['matches'])
        save(OUT/'protocol.json',plan)
        save(OUT/'preflight.json',check)
        save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','复用逐题原值和自然回答，核验颜色变化是否跨过植物资料列色边界。',parent.RUN))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    colors=spec['colour_order']
    original=parent.lines(parent.OUT/'case_results.jsonl')
    html=(parent.OUT/'native-3d.html').read_text(encoding='utf8')
    raw=json.loads(html.split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
    assert raw['colors']==colors and len(original)==len(raw['edges'])
    rows=[]
    for i,r in enumerate(original):
        if r['axis']!='name':
            continue
        assert r['ids']==raw['edges'][i]['ids'] and r['centre_scores']==raw['edges'][i]['centre_scores']
        for j,organ in enumerate(('flower','fruit')):
            ids=[pair[j] for pair in r['ids']]
            g=r['genus']
            frame=int(ids[0].split('/')[2])
            assert ids==[f'{g}/{form}/{frame}/{organ}' for form in ('common','latin')]
            values=np.asarray(r['centre_scores'],dtype=float)[:,j,:]
            assert values.shape==(2,len(colors)) and np.isfinite(values).all()
            refs=set(r['refs'][j])
            assert refs and refs < set(colors)
            outputs=[parent.canonical(a[j]) for a in r['outputs']]
            assert all(word in colors for word in outputs) and r['valid'] and r['complete']
            hits=[w in refs for w in outputs]
            if hits[0]!=hits[1]:
                outcome='common_only' if hits[0] else 'latin_only'
            else:
                outcome=('same_' if outputs[0]==outputs[1] else 'changed_')+('inside' if hits[0] else 'outside')
            mask=np.array([c in refs for c in colors])
            margins=(values[:,mask].max(axis=1)-values[:,~mask].max(axis=1)).tolist()
            rows.append(dict(genus=g,organ=organ,frame=frame,ids=ids,replay_row=i,references=sorted(refs),
                             answers=outputs,hits=hits,outcome=outcome,margins=margins,
                             hit_gain=int(hits[0])-int(hits[1]),margin_gain=margins[0]-margins[1]))
    totals={}
    for organ in ('flower','fruit'):
        arms=[r for r in rows if r['organ']==organ]
        groups=defaultdict(list)
        for r in arms:
            groups[r['genus']].append(r)
        assert len(arms)==96 and len(groups)==48 and all({r['frame'] for r in v}=={0,1} and v[0]['references']==v[1]['references'] for v in groups.values())
        scores={}
        for k in ('hit_gain','margin_gain'):
            d=np.array([np.mean([r[k] for r in v]) for v in groups.values()])
            pos,neg=int(sum(d>1e-9)),int(sum(d< -1e-9))
            p=binomtest(pos,pos+neg,p=.5).pvalue if pos+neg else 1.0
            scores[k]=dict(mean=float(d.mean()),positive=pos,negative=neg,tied=len(d)-pos-neg,corrected_p=min(1.,4*p))
        h,m=scores['hit_gain'],scores['margin_gain']
        totals[organ]=dict(counts=dict(Counter(r['outcome'] for r in arms)),
                           hits=np.asarray([r['hits'] for r in arms]).sum(0).tolist(),scores=scores,
                           by_ref_size={str(n):dict(Counter(r['outcome'] for r in arms if len(r['references'])==n))
                                        for n in sorted({len(r['references']) for r in arms})},
                           passed=all(v['corrected_p']<=.05 and v['positive']+v['negative']>=12 for v in scores.values())
                           and abs(h['mean'])>=.1 and abs(m['mean'])>=.75 and h['mean']*m['mean']>0)
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',dict(panels=totals,rows=len(rows),genera=48,gpu_seconds=0,
                                    replay=dict(run_id=parent.RUN,name='native-3d.html',sha256=file_sha(parent.OUT/'native-3d.html'))))
    shutil.copyfile(parent.OUT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    (OUT/'runtime.log').write_text('Verified original 3D payload by exact case IDs, scores, colour ordering and row indexes. Scored complete paired organ records on CPU.\n',encoding='utf8')
    roles={'protocol.json':'protocol','preflight.json':'reproducibility','centre-search.json':'reproducibility',
           'registration.json':'reproducibility','case_results.jsonl':'case_results','questions.jsonl':'questions',
           'conclusion.json':'results','runtime.log':'log',Path(__file__).name:'script'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').is_file() else cli.submit(RUN,OUT/'archive-files.json','completed','同物双名称的自然回答、参照色分差、反例和同题回放索引。')
    readback(center,OUT,RUN,rec)
    print('verified',rec['receipt_sha256'],totals,flush=True)


if __name__=='__main__':
    main()
