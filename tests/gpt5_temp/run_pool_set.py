from argparse import Namespace
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from tests.glm5.run_routine_test import run
from run_unaided_pilot import checked
from pool_set_colour import OUT, ENTRY, WHY, read, save

def registered(record,folder):
    save(OUT/'registration.json',record)
    save(OUT/'work.json',dict(record=str(folder),work=read(folder/'review.json')['scratch']))

if __name__=='__main__':
    args=Namespace(script=ENTRY,questions=OUT/'questions.jsonl',peak_gib=4,model_snapshot=None,tokenizer_sha256=None,seed=3221,
        archive_plan=OUT/'protocol.json',archive_decision='new_acquisition',archive_reason=WHY,
        archive_source_run_id=read(OUT/'history.json')['parent']['run'],center='https://server.ai2050.com',token_file=Path(sys.argv[1]),script_args=['run'])
    raise SystemExit(run(args,suite='gpt5',on_preflight=checked,on_registered=registered))
