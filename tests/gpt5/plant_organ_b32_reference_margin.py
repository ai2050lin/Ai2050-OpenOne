"""Audit the timing of reference-colour misses in the frozen crossed plant panel, CPU only."""
from collections import Counter, defaultdict
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from scipy.stats import binomtest
from plant_organ_crossed_b32 import OUT as SOURCE, workloads, layers
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,
    read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

OUT=SOURCE.parent/'plant_organ_b32_reference_margin_v1'
SCRIPT=Path(__file__)
METHOD='plant-organ-b32-reference-error-timing.v1'
RUN='plant-organ-b32-reference-error-timing-v1'
RULES=dict(scope='Open 48-genus validation set, already known overall panel accuracies. New descriptive failure diagnosis, never a fresh blind test. All 384 prompts, anchors excluded from science but retained in question identity.',
    target='Among natural wrong fruit answers in each panel, did B32 already put the best reference-listed color below the best unlisted alternative? Report separately all fruit and flower rows and final grouped scores versus actual unrestricted answer. An apparently incorrect answer means absent from a horticultural reference for that organ.',
    alternatives='Absolute, per-prompt B32 centered 11-color readout directly, and an organ-specific affine calibration with one common scalar slope and 11 offsets learned solely from the original 22 discovery genera common-name frame 0 absolute model logits; fit separately for flower and fruit. Every current case held out of calibration. No gold colour enters prediction. Source sets enter evaluation only. Ties distinct, wrong means strictly negative margin. Generic per-organ prediction from the old training mean is included.',
    rule='For each of four fruit panels and both readouts, report early wrong / natural wrong, exact one-sided binomial test against 0.5 with Bonferroni times eight, minimum 10 errors per panel. A broadly early error requires >50% and adjusted p<=.05 at all eight settings. Absolute calibration and early top colour need not agree. Count early-to-final and early-to-generated transitions separately, preserve full vectors, ties, and same-output right/wrong matched on name mode, frame and part. No claim of a causal switch at any layer.')


def active_source():
    loc=read(SOURCE/'run-location.json')
    record=Path(loc['record'])
    return loc['run_id'],Path(read(record/'review.json')['scratch'])


def prepare(cli):
    logs={}
    for key,term in [('method',METHOD),('q','花果'),('q','果色错答'),('q','器官颜色')]:
        result=cli.request('/runs?'+urlencode({key:term,'limit':100}))
        logs[term]=dict(total=result['total'],ids=[r['id'] for r in result['items']])
    if logs[METHOD]['total']:
        raise ValueError('Existing diagnostic; inspect prior record')
    origin,work=active_source()
    training,_,old=workloads()
    parents={}
    for rid,folder,needs in [(origin,work,('answer-readouts.npz','questions.jsonl','case_results.jsonl','protocol.json')),
                             (training,old,('layer-colour-readouts.npz','questions.jsonl'))]:
        receipt=cli.request('/runs/'+rid+'/receipt?verify=true')
        hashes={r['name']:r['sha256'] for r in receipt['artifacts']}
        if not receipt['readback_verified'] or any(file_sha(folder/n)!=hashes[n] for n in needs):
            raise ValueError('Native archive provenance mismatch')
        parents[rid]=dict(receipt=receipt['receipt_sha256'],files={n:hashes[n] for n in needs})
    plan=read(work/'protocol.json')
    policy=dict(rules=RULES,parents=parents)
    plan.update(title='花果原题中果色错答在答前 B32 的出现条件与末层反转',objective=RULES['target'],principle=RULES['alternatives'],
        hypothesis='The majority of actual fruit misses prefer outside-reference colours already by B32 under either readout.',
        alternatives='Late override, readout calibration, grouped aliases and the single emitted token may disagree.',criteria=RULES['rule'],
        analysis=dict(method_version=METHOD,selection=policy,code_sha256=file_sha(SCRIPT),scoring_sha256=digest(policy),
                      required_artifact_roles=['questions','case_results','results','script','protocol','log','reproducibility']))
    validate_plan(plan)
    check=cli.preflight(plan)
    if not any(m['run_id']==origin and 'same_acquisition_key' in m['reasons'] for m in check['matches']):
        raise ValueError('Native archive not proposed for reuse')
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',check)
    save(OUT/'centre-search.json',logs)
    save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','复用已核验的花果十二格验证原场，分解真实错答在 B32 已偏错、后续偏错与恢复。',origin))
    shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    return work,old


def margin(vector,refs):
    inside=[i for i,c in enumerate(layers.COLORS) if c in refs]
    outside=[i for i,c in enumerate(layers.COLORS) if c not in refs]
    return float(vector[inside].max()-vector[outside].max())


def sign(v):
    return 'in' if v>0 else 'out' if v<0 else 'tie'


def score(work,old):
    oldq=lines(old/'questions.jsonl')
    with np.load(old/'layer-colour-readouts.npz',allow_pickle=False) as d:
        assert d['ids'].tolist()==[q['case_id'] for q in oldq]
        x=d['scores'][:,33,2]
        y=d['original']
    fits={}
    for organ in ('fruit','flower'):
        ii=[i for i,q in enumerate(oldq) if (q['cohort'],q['frame'],q['mode'],q['part'])==('discovery',0,'common',organ)]
        assert len(ii)==22
        xmean=x[ii].mean(0)
        ymean=y[ii].mean(0)
        a=x[ii]-xmean
        slope=float(np.vdot(a,y[ii]-ymean)/np.vdot(a,a))
        fits[organ]=(slope,xmean,ymean)
    qs=lines(OUT/'questions.jsonl')
    output=lines(work/'case_results.jsonl')
    with np.load(work/'answer-readouts.npz',allow_pickle=False) as d:
        assert d['ids'].tolist()==[q['case_id'] for q in qs]==[r['case_id'] for r in output]
        early=d['scores'][:,33]
        final=d['native']
    rows=[]
    panels=defaultdict(list)
    for i,(q,r) in enumerate(zip(qs,output)):
        if q['cohort']!='new':
            continue
        slope,xc,yc=fits[q['part']]
        record=dict(case_id=q['case_id'],genus=q['family_id'],noun=q['noun'],mode=q['mode'],frame=q['frame'],
            organ=q['part'],refs=q['answers'],generated=r['output'],correct=r['correct'],model={})
        for method,vec in [('raw',early[i]),('calibrated',yc+slope*(early[i]-xc)),('prior',yc),('final',final[i])]:
            value=margin(vec,q['answers'])
            record['model'][method]=dict(scores=vec.tolist(),winner=layers.COLORS[int(np.argmax(vec))],margin=value,sign=sign(value))
        panels[f"{q['mode']}-{q['frame']}-{q['part']}"].append(record)
        rows.append(record)
    report={}
    matched={}
    for k,rr in panels.items():
        errs=[r for r in rr if not r['correct']]
        report[k]=dict(n=len(rr),wrong=len(errs),methods={},final_group_color_matches_text=sum(
            r['model']['final']['winner']==('gray' if r['generated']=='grey' else r['generated']) for r in rr))
        for m in ('raw','calibrated','prior'):
            misses=sum(r['model'][m]['sign']=='out' for r in errs)
            signatures=Counter((r['model'][m]['sign']+'->'+('right' if r['correct'] else 'wrong')) for r in rr)
            grouped=Counter(r['model'][m]['sign']+'->'+r['model']['final']['sign'] for r in rr)
            exact=min(1.,8*binomtest(misses,len(errs),.5,alternative='greater').pvalue) if errs else 1.
            report[k]['methods'][m]=dict(early_wrong=misses,fraction=misses/len(errs) if errs else None,
                transitions=dict(signatures),to_final_group=dict(grouped),
                same_wrong_colour=sum(r['model'][m]['winner']==('gray' if r['generated']=='grey' else r['generated']) for r in errs),
                adjusted_p=exact if m!='prior' and k.endswith('-fruit') else None,
                passed=bool(m!='prior' and k.endswith('-fruit') and len(errs)>=10 and misses>len(errs)/2 and exact<=.05))
        matched[k]=[]
        for color in sorted(set(r['generated'] for r in rr)):
            good=sorted(r['case_id'] for r in rr if r['correct'] and r['generated']==color)
            bad=sorted(r['case_id'] for r in rr if not r['correct'] and r['generated']==color)
            if good and bad:
                matched[k].append(dict(output=color,right=good,wrong=bad))
    assert len(rows)==384 and len(panels)==8 and all(len(r)==48 for r in panels.values())
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'matching-output-contrasts.json',matched)
    save(OUT/'conclusion.json',dict(panels=report,broad_early_error=all(report[k]['methods'][m]['passed'] for k in panels if k.endswith('fruit') for m in ('raw','calibrated')),
        fits={o:dict(slope=v[0],xmean=v[1].tolist(),ymean=v[2].tolist()) for o,v in fits.items()},new_gpu_seconds=0))


def main():
    checked_dir(OUT,32*2**20,operation='果色错答原场复核')
    center=Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    cli=Client(CENTER,token_file=TOKEN_FILE)
    if not (OUT/'registration.json').exists():
        work,old=prepare(cli)
    else:
        _,work=active_source()
        _,_,old=workloads()
        if file_sha(SCRIPT)!=read(OUT/'protocol.json')['analysis']['code_sha256']:
            raise ValueError('Registered script changed')
    status='completed'
    try:
        score(work,old)
        msg='CPU reanalysis complete. Recorded all 384 open prompts and eight panels.'
    except Exception as exc:
        status='failed'
        msg=repr(exc)
        save(OUT/'conclusion.json',dict(terminal=status,error=msg))
    (OUT/'runtime.log').write_text(msg+'\n',encoding='utf8')
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    files={'protocol.json':'protocol','preflight.json':'reproducibility','registration.json':'reproducibility','centre-search.json':'reproducibility',
        'questions.jsonl':'questions','case_results.jsonl':'case_results','matching-output-contrasts.json':'evidence',
        'conclusion.json':'results','runtime.log':'log',SCRIPT.name:'script'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in files.items() if (OUT/k).is_file()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').is_file() else cli.submit(RUN,OUT/'archive-files.json',status,'原场果色错答的 B32 和最终参考色边际及同答对错对照。')
    readback(center,OUT,RUN,receipt)
    print(status,receipt['receipt_sha256'],flush=True)
    if status=='failed':
        raise ValueError(msg)


if __name__=='__main__':
    main()
