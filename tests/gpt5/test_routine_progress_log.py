"""A wrapper heartbeat and a real child must both survive in the same file."""
from argparse import Namespace
from contextlib import ExitStack
from itertools import count
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from tests.glm5 import run_routine_test as runner


class ProgressLogTest(unittest.TestCase):
    def test_wrapper_and_child_share_write_position(self):
        base = checked_dir(ROOT/'tests/gpt5_temp')
        with TemporaryDirectory(dir=base) as tmp, ExitStack() as stack:
            root = Path(tmp)
            suite = root/'tests/gpt5'
            suite.mkdir(parents=True)
            script = suite/'heartbeat_fixture.py'
            script.write_text("from pathlib import Path\nimport time\nprint('child first',flush=True)\n"
                "end=time.monotonic()+20\nwhile '[wrapper]' not in Path('output.log').read_text() and time.monotonic()<end: time.sleep(.05)\n"
                "print('child last',flush=True)\nPath('conclusion.json').write_text('{}')\n",encoding='utf-8')
            qs = suite/'fixture.jsonl'
            qs.write_text('{}\n',encoding='utf-8')
            script_sha,qs_sha = runner.digest(script),runner.digest(qs)
            acq = dict(model_snapshot='fixture',tokenizer_sha256='fixture',seed=1,entrypoint_sha256=script_sha,
                questions_file_sha256=qs_sha,environment_sha256=runner.spec_digest({}),generation={'script_args':[]})
            spec = dict(execution_args=[],entrypoint_sha256=script_sha,dataset={'questions_file_sha256':qs_sha},acquisition=acq)
            plan = suite/'fixture-plan.json'
            plan.write_text(json.dumps(spec),encoding='utf-8')
            client = Mock()
            client.preflight.return_value={'preflight_id':'local','matches':[]}
            client.start.side_effect=lambda pre,rid,*_:dict(id=rid,state='running',preflight_id='local')
            client.submit.return_value=dict(archive_state='fixture',cleanup_allowed=True)
            ticks = count(0,61)
            for name,value in dict(ROOT=root,validate_plan=lambda p:None,runtime_identity=lambda:{},
                    storage_dir=lambda *args:root,cleanup_scratch=lambda *args:{},checkout_revision=lambda:'fixture',
                    time=SimpleNamespace(monotonic=lambda:next(ticks),time_ns=runner.time.time_ns)).items():
                stack.enter_context(patch.object(runner,name,value))
            args=Namespace(archive_plan=plan,archive_decision='new_acquisition',archive_reason='isolated engineering fixture',
                archive_source_run_id='',script=script,questions=qs,peak_gib=.001,script_args=[],
                model_snapshot=None,tokenizer_sha256=None,seed=None)
            self.assertEqual(runner.run(args,suite='gpt5',archive_client=client),0)
            log, = (suite/'result/routine-work').glob('*/output.log')
            self.assertRegex(log.read_text(),r'(?s)^child first\s+\[wrapper\] running elapsed=\d+s; child must report batch progress/GPU usage\s+child last\s*$')


if __name__=='__main__':
    unittest.main()
