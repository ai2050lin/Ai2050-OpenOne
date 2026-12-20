"""Register the actual serialization failure of the first grid review."""
import sys, time, json, traceback, shutil, re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client, runtime_identity, digest, file_sha, save, validate_plan
from deploy.storage_policy import check_write,checked_dir
START=time.monotonic()
BASE=ROOT/'tests/gpt5/result'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def step(s,i,n):
    d=time.monotonic()-START
    line=f'{s} {i}/{n} elapsed={d:.1f}s ETA={d*(n-i)/max(i,1):.1f}s'
    print(line,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)
OUT=BASE/'p4431'/'glm-grid'
assert not (OUT/'server-receipt.json').exists()
rid=read(OUT/'reproducibility.json')['run_id']
assert rid.startswith('p4431-glm-grid-')
client=Client(token_file=Path(sys.argv[1]))
report=dict(status='failed',error="TypeError: Object of type function is not JSON serializable when serializing max_abs_error_at_final. Output.log recorded computation end only. All derived arrays excluded from conclusions. Re-register corrected code.")
step('serialization_failed',1,1)
save(OUT/'conclusion.json',report)
roles={'protocol.json':'protocol','questions.json':'questions','test.py':'script','reproducibility.json':'reproducibility',
       'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','map.npz':'derived','example.npz':'derived'}
manifest=OUT/'archive-files.json'
save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
receipt=client.submit(rid,manifest,"failed",json.dumps(report,ensure_ascii=False))
print(rid,receipt['archive_state'],receipt['readback_verified'])
