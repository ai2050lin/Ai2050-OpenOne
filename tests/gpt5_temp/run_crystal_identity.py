from argparse import Namespace
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from tests.glm5.run_routine_test import run
from run_unaided_pilot import checked
from crystal_identity import ENTRY,LAST,stage_dir,read,save
stage=sys.argv[1];out=stage_dir(stage)
def registered(reg,folder):
    save(out/'registration.json',reg);save(out/'work.json',dict(record=str(folder),work=read(folder/'review.json')['scratch']))
if __name__=='__main__':
    parent=read(LAST/'closeout.json')['run'] if stage=='discovery' else read(stage_dir('discovery')/'registration.json')['id']
    args=Namespace(script=ENTRY,questions=out/'questions.jsonl',peak_gib=4,model_snapshot=None,tokenizer_sha256=None,seed=3215,
        archive_plan=out/'protocol.json',archive_decision='new_acquisition',archive_reason=read(out/'material.json')['why'],archive_source_run_id=parent,
        center='https://server.ai2050.com',token_file=Path(sys.argv[2]),script_args=['run',stage])
    raise SystemExit(run(args,suite='gpt5',on_preflight=checked,on_registered=registered))
