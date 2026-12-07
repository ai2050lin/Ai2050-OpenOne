"""Join only measured stages of the white source experiment and archive the same-question replay."""
from pathlib import Path
import json
import shutil
import sys

import numpy as np
from tokenizers import Tokenizer
import white_report_instruction_cross as run
from white_report_instruction_cross import BASE, HERE, OLD, SITES, OUT, RUN, SCRIPT, REPO, read, save, rows

VIEW = HERE/'white_report_instruction_cross.html'
QA = HERE.parent/'gpt5_temp/check_white_report_cross.cjs'


def compile_replay():
    state = read(OUT/'conclusion.json')
    questions = rows(OUT/'questions.jsonl')
    archived = {r['case_id']:r for r in read(OLD/'case_results.json')}
    tok = Tokenizer.from_file(str(run.MDL/'tokenizer.json'))
    records = []
    for stage,gate in state['gates'].items():
        old = np.load(SITES/'B36-sites.npz')
        new_path = OUT/(stage+'-B36.npz')
        actual_path = OUT/(stage+'-outputs.json')
        actual = {r['case_id']:r for r in read(actual_path)} if actual_path.exists() else {}
        panel = rows(OUT/'technical-questions.jsonl') if stage=='technical' else [q for q in questions if q['stage']==stage]
        new = np.load(new_path) if new_path.exists() else None
        for q in panel:
            cid = q['case_id']
            use_old = stage!='technical' and q['origin']=='archived'
            response = (archived if use_old else actual).get(cid)
            result = (old if use_old else new)
            gua = None
            if result is not None and cid in result['ids'].tolist():
                i = result['ids'].tolist().index(cid)
                u = result['units'].tolist().index(6198)
                gua = result['GUA'][i,:,u].tolist()
            pos = [q['noun_span'][-1],q['attribute_position'],len(q['input_ids'])-1]
            cell = q.get('cell',q['arm'])
            records.append(dict(case_id=cid,stage=stage,family_id=q['family_id'],noun=q['noun'],frame=q['frame'],
                cell=cell,expected=q['expected'],prompt=q['prompt'],input_ids=q['input_ids'],
                positions=pos,site_ids=[q['input_ids'][j] for j in pos],
                site_text=[tok.decode([q['input_ids'][j]],skip_special_tokens=False) for j in pos],
                origin='archived' if use_old else 'acquired',output=response['output'] if response else None,
                eos=response['eos'] if response else None,tokens=response['tokens'] if response else None,
                correct=(response['eos'] and response['output'].strip()==q['expected']) if response and stage!='technical' else None,
                GUA=gua,missing=('该阶段未保存原值' if gua is None else None)))
        old.close()
        if new is not None:
            new.close()
    run.write_questions(OUT/'case_results.jsonl',records)
    lib = REPO/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    document = VIEW.read_text(encoding='utf-8').replace('/*LIB*/',lib.read_text(encoding='utf-8')).replace(
        '__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf-8'))
    payload = dict(records=records,gates={s:v['passed'] for s,v in state['gates'].items()},unrun=state['unrun'])
    (OUT/'white-source-3d.html').write_text(document.replace('__DATA__',json.dumps(payload,ensure_ascii=False,
        allow_nan=False).replace('</','<\\/')),encoding='utf-8')
    print('Prepared',len(records),'question-linked records',flush=True)


def archive():
    check = read(OUT/'browser-check.json')
    assert check['verified'] and check['records']==len(rows(OUT/'case_results.jsonl'))
    assert run.file_sha(SCRIPT)==read(OUT/'protocol.json')['entrypoint_sha256']
    files = {'protocol.json':'protocol','questions.jsonl':'questions','conclusion.json':'results',
             'case_results.jsonl':'case_results','white-source-3d.html':'derived'}
    for f in (SCRIPT,Path(__file__),VIEW,QA):
        shutil.copyfile(f,OUT/f.name)
        files[f.name]='script' if f==SCRIPT else 'reproducibility'
    for name in ['browser-check.json','centre-search.json','registration.json','preflight.json','technical-questions.jsonl']:
        files[name]='reproducibility'
    for suffix,role in [('-B36.npz','native_field'),('.log','log'),('-gate.json','reproducibility'),
                        ('-outputs.json','case_results'),('-panel.json','case_results')]:
        for stage in run.BUDGET:
            f=OUT/(stage+suffix)
            if f.is_file():
                files[f.name]=role
    manifest = OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in files.items()]))
    cli = run.Client(run.CENTER,token_file=run.TOKEN_FILE)
    center = run.Center(run.CENTER,run.TOKEN_FILE)
    run.assert_closed(center)
    gates = read(OUT/'conclusion.json')['gates']
    state = 'failed' if any('execution_failure' in g for g in gates.values()) or not gates['technical']['passed'] else 'completed'
    receipt = read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(
        RUN,manifest,state,'实际自然回答、技术复算、逐组评分、反例、未运行的组和三处同题原值。')
    run.readback(center,OUT,RUN,receipt)
    print('Verified private readback for',len(receipt['artifacts']),'objects.',flush=True)


if __name__=='__main__':
    {'compile':compile_replay,'archive':archive}[sys.argv[1]]()
