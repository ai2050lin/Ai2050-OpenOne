"""Restore the report and viewer from the frozen, already computed per-question score rows."""
from collections import Counter
from pathlib import Path
import json
import shutil
from urllib.parse import urlencode
import numpy as np
import plant_colour_coordinate_transfer as src
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,
                                         digest,file_sha,read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

OUT=src.OUT.parent/'plant_colour_coordinate_replay_v2'
RUN='plant-colour-coordinate-replay-v2'
METHOD='plant-colour-coordinate-replay.v2'


def rebuild():
    rows=lines(OUT/'case_results.jsonl');masks=read(OUT/'candidate-freeze.json')['candidate_sets']
    colors=src.late.parent.organ.parent.layers.COLORS;assert len(rows)==192 and len({r['id'] for r in rows})==192
    coordinates={};summaries={};maxerr=0.
    for b in src.BLOCKS:
        for k in src.BUDGET:
            key=f'B{b}/{k}';m=masks[str(b)][str(k)];coords=m['coords'];coordinates[key]=coords
            assert len(set(coords))==k and len(m['controls'])==32
            assert all(len(set(c))==k and set(c).isdisjoint(coords) for c in m['controls'])
            strata={};boundary=Counter()
            for r in rows:
                s=r['blocks'][key];mask=np.array([x in r['refs'] for x in colors])
                a,h,z=(np.array(s[t]) for t in ('before','subset','after'))
                maxerr=max(maxerr,float(abs(np.abs(h-z)-s['colour_errors']).max()),
                           abs(abs(h-z).mean()-s['mae']),abs(abs(a-z).mean()-s['no_update']))
                side=lambda x:int(np.sign(v)) if abs(v:=src.late.contrast(x,mask))>1e-9 else 0
                old,real,sub=map(side,(a,z,h))
                boundary['actual_flip']+=int(old!=real);boundary['recovered']+=int(old!=real and real==sub)
                boundary['stable']+=int(old==real);boundary['false_flip']+=int(old==real and sub!=real)
            for mode in ('common','latin'):
                for frame in (0,1):
                    arms=[r for r in rows if r['mode']==mode and r['frame']==frame]
                    assert len(arms)==len({r['genus'] for r in arms})==48
                    er,no,match=[np.array([r['blocks'][key][s] for r in arms]) for s in ('mae','no_update','matched_median')]
                    a=src.compare(er,no);bscore=src.compare(er,match)
                    strata[f'{mode}/{frame}']=dict(mae=float(er.mean()),no_update=a,matched_random=bscore,
                                                   passed=bool(m['matched'] and a['passed'] and bscore['passed']))
            summaries[key]=dict(panels=strata,matched=m['matched'],max_mean_rank_mismatch=float(np.max(m['rank_mismatch'])),
                                passed=all(v['passed'] for v in strata.values()),boundary=dict(boundary))
    assert maxerr<1e-9
    save(OUT/'conclusion.json',dict(summary=summaries,held_prompts=len(rows),discovery_genera=48,transfer_genera=48,
        freeze=file_sha(OUT/'candidate-freeze.json'),restored_row_error=maxerr,gpu_seconds=0,
        data_type='Native residual coordinates, acquisition after block update; previous study scored these exact same rows.'))
    template=(OUT/'fruit_coordinate_replay.html').read_text(encoding='utf8')
    lib=src.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    lim=max(abs(v) for r in rows for val in r['blocks'].values() for t in ('before','after','subset') for v in val[t])
    payload=json.dumps(dict(rows=rows,colors=colors,coordinates=coordinates,limit=lim),ensure_ascii=False)
    html=template.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (OUT/'coordinate-3d.html').write_text(html.replace('__DATA__',payload.replace('</','<\\/')),encoding='utf8')


def main():
    checked_dir(OUT,96*2**20,operation='从已冻结的坐标逐题结果修复回放')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    names=['case_results.jsonl','questions.jsonl','candidate-freeze.json','conclusion.json','protocol.json','fruit_coordinate_replay.html']
    r=src.late.parent.earlier.verify(cli,src.OUT,src.RUN,names)
    assert read(src.OUT/'conclusion.json')==dict(status='failed',error='NameError("name \'json\' is not defined")')
    spec=dict(earlier_receipt=r,rule=src.RULE,repair='Reuse archived rows and masks byte-for-byte; regenerate exact same summary and viewer. No selection or model execution.',
              sources={n:file_sha(src.OUT/n) for n in names},code={Path(__file__).name:file_sha(Path(__file__)),Path(src.__file__).name:file_sha(Path(src.__file__))})
    if not (OUT/'registration.json').exists():
        hist={}
        for k,v in [('method',METHOD),('method',src.METHOD),('q','残差坐标')]:
            response=cli.request('/runs?'+urlencode({k:v,'limit':100}))
            hist[v]=dict(total=response['total'],ids=[x['id'] for x in response['items']])
        assert hist[METHOD]['total']==0 and src.RUN in hist[src.METHOD]['ids'];save(OUT/'centre-search.json',hist)
        plan=read(src.OUT/'protocol.json')
        plan.update(title='原坐标选择与逐题结果的回放修复及分数核验',
                    analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(spec['code']),scoring_sha256=digest(spec),
                                  required_artifact_roles=['questions','case_results','results','protocol','log','script','reproducibility']))
        validate_plan(plan);c=cli.preflight(plan);assert any(x['run_id']==src.RUN and 'same_acquisition_key' in x['reasons'] for x in c['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',c);save(OUT/'registration.json',cli.start(c,RUN,'analysis_only','保留原版失败回执，复用完全相同的候选与逐题结果，修复回放序列化。',src.RUN))
    assert read(OUT/'protocol.json')['analysis']['selection']==spec
    for n in ('case_results.jsonl','questions.jsonl','candidate-freeze.json','fruit_coordinate_replay.html'):
        shutil.copyfile(src.OUT/n,OUT/n);assert file_sha(OUT/n)==spec['sources'][n]
    rebuild()
    (OUT/'runtime.log').write_text('Recovered 192 original score rows and six frozen candidate sets. No fitting or GPU.\n',encoding='utf8')
    files={'case_results.jsonl':'case_results','questions.jsonl':'questions','candidate-freeze.json':'reproducibility',
           'fruit_coordinate_replay.html':'reproducibility','coordinate-3d.html':'derived','protocol.json':'protocol','conclusion.json':'results',
           'runtime.log':'log','centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility'}
    for p in (Path(__file__),Path(src.__file__)):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','原坐标清单、逐题数值、完整评分和同题回放。')
    readback(center,OUT,RUN,rec);print(rec['receipt_sha256'],flush=True)


if __name__=='__main__':main()
