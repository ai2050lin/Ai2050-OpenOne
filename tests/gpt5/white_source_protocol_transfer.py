"""Does an object's measured sensitivity to explicit source instructions transfer to a fallible report?"""
from collections import defaultdict
import json
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from scipy.stats import spearmanr
import white_same_word_source_onset as source
import colour_source_prior_transfer as weak
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,
                                         validate_plan,save,write_questions)
from white_source_shape_field_preflight import lines

HERE=Path(__file__).resolve().parent
OUT=HERE/'result/white_source_protocol_transfer_v1'
RUN='white-source-protocol-transfer-v1'
METHOD='white-source-protocol-transfer.v1'
RULE=('Same model and white/gray palette, same exact 48 nouns and family IDs, all previously exposed. '
      'For the directive protocol let X=final margin recall minus copy-white, requiring actual identical '
      'full white answers and first token. For the fallible sensor protocol measure Y=margin no-report minus '
      'white-report. The same question suffix, answer order and physical outline must be present within each '
      'fallible pair. Do not filter by target answer or confidence, preserve actual first token separately. '
      'The directive and fallible recordings have different wording; no strength is causally isolated. '
      'Fit on eligible first-frame 16 discovery families, evaluate each frame of the other 32 families. '
      'All fits use fixed additive linear ridge with intercept, each feature block centered and scaled on '
      'training rows only; penalty .25. Primary forecast adds X to baseline using visible binary answer order, '
      'noun character/token count and same-object measured weak no-report margin. Compare with mean, '
      'full baseline, baseline plus directive recall margin instead of X, and the same primary forecast whose '
      'X input is permuted deterministically among evaluation objects within the same binary order and noun '
      'token count; keep other inputs of the original object, omit singleton matching cells. Primary gate is '
      '>=12 families per comparison, >=10% MAE reduction vs each of the four controls, paired one-sided exact '
      'sign p*8<=.05 in both frames. Prespecify descriptive substitution of previously frozen hs[16] attribute '
      'and hs[38] answer source-minus-copy forecasts for observed X using the identical fit; keep all original '
      'predictions, frame shifts, within-order ranks, source texts and adverse cases. Zero new GPU; this predicts '
      'a separate protocol, not the final behaviour of a prompt without observing any model state.')


def main():
    checked_dir(OUT,32*2**20,operation='比较指令选源与固定问句的可错色卡报告')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    if (OUT/'server-receipt.json').exists():
        readback(center,OUT,RUN,read(OUT/'server-receipt.json'));return
    verify=source.writer.VERIFY
    white=source.writer.white
    raw=source.prior.raw
    loc=read(weak.experiment.OUT/'run-location.json')
    work=Path(read(Path(loc['record'])/'review.json')['scratch'])
    rec=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    assert rec['readback_verified'] and rec['receipt_sha256']==read(work/'server-receipt.json')['receipt_sha256']
    files={e['name']:e['sha256'] for e in rec['artifacts']}
    for n in ('questions.jsonl','case_results.jsonl','protocol.json','conclusion.json'):assert file_sha(work/n)==files[n]
    originals=read(source.OUT/'protocol.json')['analysis']['selection']
    origins={'weak':rec['receipt_sha256'],'same_word':verify(cli,source.OUT,source.RUN,['case_results.jsonl','protocol.json','fit-freeze.json','conclusion.json']),
             'weak_prior':verify(cli,weak.OUT,weak.RUN,['conclusion.json','case_results.json','protocol.json'])}
    origins['raw']=cli.request('/runs/'+white.RUN+'/receipt?verify=false')['receipt_sha256']
    assert origins['raw']==originals['parents']['white']
    weakplan=read(work/'protocol.json')
    assert weakplan['acquisition']['model_snapshot']==read(white.OUT/'protocol.json')['acquisition']['model_snapshot']
    assert weakplan['acquisition']['tokenizer_sha256']==read(white.OUT/'protocol.json')['acquisition']['tokenizer_sha256']
    palette=weakplan['analysis']['selection']['palette']
    white_palette=read(white.PREFLIGHT/'frozen-contract.json')['palette']
    assert all(palette[k]==white_palette[k] for k in ('white','gray'))
    spec=dict(rule=RULE,parents=origins,split=originals['split'],palette=white_palette,
              helpers={p.name:file_sha(p) for p in (Path(source.__file__),HERE/'white_report_transfer.html')})
    if not (OUT/'registration.json').exists():
        search={}
        for k,v in [('method',METHOD),('method',weak.METHOD),('method',source.METHOD),('q','可错')]:
            result=cli.request('/runs?'+urlencode({k:v,'limit':100}))
            search[v]=dict(total=result['total'],ids=[x['id'] for x in result['items']])
        assert search[METHOD]['total']==0
        save(OUT/'centre-search.json',search)
        plan=read(work/'protocol.json')
        plan.update(title='固定同一问题时，物体对可错报告的反应能否由强指令场预测',objective=RULE,criteria=RULE,
             principle='Transport a within-object measured colour-preference contrast between two verified protocols.',
             hypothesis='An object has a transferable sensitivity to seeing a white report beyond lexical and no-report priors.',
             alternatives='Question wording, answer order, weak no-report margin, and object effects unrelated to source conditions.',
             analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(spec),code_sha256=file_sha(Path(__file__)),
                           required_artifact_roles=['questions','case_results','protocol','log','results','script','reproducibility']))
        validate_plan(plan);pf=cli.preflight(plan)
        assert any(r['run_id']==loc['run_id'] and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','保持同物和色词，比较两个已测协议中每个物名的选色分差。',loc['run_id']))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    qs=lines(white.OUT/'questions.jsonl')
    weakq={(q['family'],q['frame'],q['arm']):q for q in lines(work/'questions.jsonl')}
    response={r['case_id']:r['clean'] for r in lines(work/'case_results.jsonl')}
    observed=lines(source.OUT/'case_results.jsonl');early={(r['family'],r['frame']):r for r in observed}
    needed={q['case_id'] for q in qs if q['arm'] in ('recall','copy')}
    source_files=defaultdict(list)
    for recrow in read(white.OUT/'case_results.json'):
        if recrow['case_id'] in needed:
            path=white.OUT/recrow['artifact'] if 'artifact' in recrow else raw.STABLE/'native-attribution-v2.npz'
            source_files[path].append((recrow['case_id'],recrow['artifact_row']))
    # Recheck the exact local raw slice against the verified manifests before using its objective array.
    parents={white.OUT:white.RUN,raw.STABLE:'qwen14-white-source-shape-field-calibration-v2'}
    for root,rid in parents.items():
        live=cli.request('/runs/'+rid+'/receipt?verify=false')
        assert live['receipt_sha256']==originals['parents']['white' if root==white.OUT else 'pilot_objectives']
        hashes={x['name']:x['sha256'] for x in live['artifacts']}
        for path in source_files:
            if path.parent==root:assert file_sha(path)==hashes[path.name]
    scores={}
    for path,rows in source_files.items():
        with np.load(path,allow_pickle=False) as z:
            ids=z['ids'].tolist();values=z['objectives']
            for cid,j in rows:
                assert ids[j]==cid;scores[cid]=float(values[j,1])
    assert len(scores)==192
    rows=[]
    for family in sorted(originals['split']['fit']+originals['split']['test']):
        for f in (0,1):
            a,b=[next(q for q in qs if (q['family_id'],q['frame'],q['arm'])==(family,f,k)) for k in ('recall','copy')]
            wa,wb=[weakq[family,f,k] for k in ('recall','agree')]
            assert a['noun']==wa['noun']==wb['noun'] and wa['choices']==wb['choices'] and wa['shape']==wb['shape']
            mark=('Considering the object' if f==0 else 'Weigh the object')
            assert wa['prompt'].split(mark)[1]==wb['prompt'].split(mark)[1]
            wa0,wb0=[response[q['case_id']] for q in (wa,wb)]
            x=scores[a['case_id']]-scores[b['case_id']]
            ok=a['archived_output'].strip().casefold()==b['archived_output'].strip().casefold()=='white' and a['original_first']==b['original_first']
            key=(family,f)
            if key in early:assert abs(early[key]['target']-x)<1e-9
            rows.append(dict(family=family,noun=a['noun'],frame=f,eligible=ok,cohort='fit' if family in originals['split']['fit'] else 'test',
               input_ids_by_case=[q['case_id'] for q in (a,b,wa,wb)],prompts=[q['prompt'] for q in (a,b,wa,wb)],length=len(a['noun_span']),
               first_tokens=[a['original_first'],b['original_first'],wa0['top'],wb0['top']],choice=wa['choices'],
               margins=[scores[a['case_id']],scores[b['case_id']],wa0['white_minus_gray'],wb0['white_minus_gray']],
               actual=x,target=wa0['white_minus_gray']-wb0['white_minus_gray'],early={s:early[key]['layers'][s]['predictions']['source'] for s in ('16/attribute','38/answer')} if key in early else {}))
    fit=np.array([i for i,r in enumerate(rows) if r['cohort']=='fit' and r['frame']==0 and r['eligible']])
    test=np.array([i for i,r in enumerate(rows) if r['cohort']=='test'])
    assert len(fit)==15 and len(test)==64
    core=np.array([[r['choice']=='white or gray',len(r['noun']),r['length']] for r in rows],dtype='d')
    x=np.array([r['actual'] for r in rows]);y=np.array([r['target'] for r in rows])
    marg=np.array([r['margins'] for r in rows])
    small=[source.kernel(core[fit],core[test]),source.kernel(marg[fit,2:3],marg[test,2:3])]
    def predict(data,values):
        return source.predict(small+[source.kernel(data[fit,None],values[:,None])],y[fit])
    pred={'mean':np.full(len(test),y[fit].mean()),'baseline':source.predict(small,y[fit]),'recall_only':predict(marg[:,0],marg[test,0]),
          'measured_source':predict(x,x[test])}
    for site in ('16/attribute','38/answer'):pred[site]=predict(x,np.array([rows[i]['early'][site] for i in test]))
    results={}
    held=[rows[i] for i in test]
    for j,row in enumerate(held):row['predictions']={k:float(v[j]) for k,v in pred.items()}
    for f in (0,1):
        valid=[i for i,r in enumerate(held) if r['frame']==f and r['eligible']]
        groups=defaultdict(list)
        for i in valid:groups[held[i]['choice'],held[i]['length']].append(i)
        m={j:g[(n+1)%len(g)] for g in groups.values() if len(g)>1 for n,j in enumerate(g)}
        swapped=x[test].copy()
        for i,j in m.items():swapped[i]=x[test][j]
        neg=predict(x,swapped)
        er=abs(y[test]-pred['measured_source'])
        comps={}
        for k,base in [*[(k,pred[k]) for k in ('mean','baseline','recall_only')],('wrong_noun',neg)]:
            idx=valid if k!='wrong_noun' else list(m)
            c=source.writer.paired(er[idx],abs(y[test][idx]-base[idx]),8)
            c['passed']=bool(c['passed'] and len(idx)>=12);comps[k]=c
        for i,j in m.items():held[i].update(mismatched=held[j]['family'],mismatched_prediction=float(neg[i]))
        strata={}
        for order in ('white or gray','gray or white'):
            idx=[i for i in valid if held[i]['choice']==order]
            us=x[test][idx];vs=y[test][idx]
            strata[order]=dict(n=len(idx),rho=float(spearmanr(us,vs).statistic) if np.ptp(us) and np.ptp(vs) else None)
        results[str(f)]=dict(comparisons=comps,passed=all(c['passed'] for c in comps.values()),within_order=strata,
               first_changed=sum(held[i]['first_tokens'][2]!=held[i]['first_tokens'][3] for i in valid),
               late_vs_early_mae={k:float(abs(y[test][valid]-v[valid]).mean()) for k,v in pred.items()})
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',dict(fit=len(fit),held=len(test),results=results,passed=all(z['passed'] for z in results.values()),gpu_seconds=0))
    shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=(HERE/'white_report_transfer.html').read_text(encoding='utf8')
    page=template.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    payload=json.dumps(held,ensure_ascii=False,separators=(',',':'))
    (OUT/'transfer-3d.html').write_text(page.replace('__DATA__',payload.replace('</','<\\/')),encoding='utf8')
    (OUT/'runtime.log').write_text('Verified two native protocols and exact family, question/answer and palette identity; 96 pairs across protocols.\n',encoding='utf8')
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol','centre-search.json':'reproducibility',
           'preflight.json':'reproducibility','registration.json':'reproducibility','runtime.log':'log','transfer-3d.html':'derived'}
    for p in (Path(__file__),Path(source.__file__),HERE/'white_report_transfer.html'):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    verified=cli.submit(RUN,OUT/'archive-files.json','completed','跨协议的实际分差、基线与每题失败均归档。')
    readback(center,OUT,RUN,verified);print(verified['receipt_sha256'],flush=True)


if __name__=='__main__':main()
