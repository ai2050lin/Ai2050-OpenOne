from pathlib import Path
import sys,shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
from green_source_shape_technical import CENTER,TOKEN_FILE,Center,Client,assert_closed,file_sha,read,save,readback

base=Path(__file__).resolve().parents[1]/'gpt5'
out=base/'result/plant_answer_genus_swap_v1'
rid='plant-answer-genus-swap-v1'
cli,c=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(c)
frozen=read(out/'protocol.json')['analysis']['selection']['scripts']
roles={'questions.jsonl':'questions','protocol.json':'protocol','registration.json':'reproducibility','preflight.json':'reproducibility','centre-search.json':'reproducibility','runtime.log':'log','conclusion.json':'results'}
for n,h in frozen.items():
    p=out/n
    if not p.exists():shutil.copyfile(base/n,p)
    assert file_sha(p)==h
    roles[n]='script' if p.suffix=='.py' else 'reproducibility'
msg='IndexError: too many indices for array: array is 3-dimensional, but 4 were indexed. Access to donor_feature failed before any donor scoring or 3D output; retry must use corrected version.'
(out/'runtime.log').write_text(msg+'\n',encoding='utf8')
save(out/'conclusion.json',dict(status='failed',reason=msg,new_gpu_seconds=0,donor_comparisons_scored=0,missing=['case_results.jsonl','same-question-3d.html']))
save(out/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items()]))
rec=cli.submit(rid,out/'archive-files.json','failed',msg)
readback(c,out,rid,rec);print(rec['receipt_sha256'])
