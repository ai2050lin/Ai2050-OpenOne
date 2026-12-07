from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
import white_u5187_source_transfer as v

out=v.OUT
v.checked_dir(out,8*2**20,operation='白色来源技术失败归档')
assert v.file_sha(v.SCRIPT)==v.read(out/'protocol.json')['analysis']['selection']['code'][v.SCRIPT.name]
rows=v.lines(v.onset.OUT/'case_results.jsonl')
assert len(rows)==64 and len({r['family'] for r in rows})==32
v.save(out/'conclusion.json',dict(status='failed',reason='Derived score export contains only 32 evaluated families, missing 16 calibration families. Raw objectives available in original native archive. Stopped before opening G/U/A or testing any hypothesis.',expected_family_frames=96,found_family_frames=len(rows),gpu_minutes=0))
shutil.copyfile(v.WHITE/'questions.jsonl',out/'questions.jsonl')
v.write_questions(out/'case_results.jsonl',[dict(case_id=q['case_id'],status='not_scored',reason='material_gate_failed') for q in v.lines(out/'questions.jsonl')])
(out/'runtime.log').write_text('audit(): expected 96 family/frame views, received 64. No neuron read and no scores.\n',encoding='utf8')
files={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','runtime.log':'log',
       'centre-search.json':'reproducibility','registration.json':'reproducibility','preflight.json':'reproducibility'}
for p in (v.SCRIPT,v.VIEW):
    shutil.copyfile(p,out/p.name)
    files[p.name]='script' if p==v.SCRIPT else 'reproducibility'
v.save(out/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='core') for n,role in files.items()]))
receipt=v.Client(v.CENTER,token_file=v.TOKEN_FILE).submit(v.RUN,out/'archive-files.json','failed','材料门失败。派生表只有32家族，未读单元和评分；16个发现家族须从既存原场取得原始目标。')
v.readback(v.Center(v.CENTER,v.TOKEN_FILE),out,v.RUN,receipt)
print('Verified failed run',len(receipt['artifacts']))
