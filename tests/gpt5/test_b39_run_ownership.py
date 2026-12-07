"""Exercise genuine OS lock contention without a GPU or a network connection."""
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import b39_late_role_natural as runner
from deploy.storage_policy import checked_dir
from shared.dist_protocol.mechanism_trace import GpuLease


class OwnershipTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        scratch = checked_dir(HERE.parent/'gpt5_temp/workflow-followup-qa')
        self.root = Path(stack.enter_context(TemporaryDirectory(dir=scratch)))
        archive = self.root/'archive'
        archive.mkdir()
        work = self.root/'work'
        work.mkdir()
        for key,value in {'ROOT':self.root,'WORK':work,'ARCHIVE':archive}.items():
            stack.enter_context(patch.object(runner,key,value))
        self.gpu = self.root/'gpu.lock'
        stack.enter_context(patch.object(runner,'GpuLease',side_effect=lambda path:GpuLease(path or self.gpu)))
        self.prepared = stack.enter_context(patch.object(runner,'prepared',return_value=({},[{}],'freeze')))
        stack.enter_context(patch.object(runner.execution,'connection',return_value=object()))
        self.register = stack.enter_context(patch.object(runner,'registration',return_value='isolated'))
        self.capture = stack.enter_context(patch.object(runner,'capture'))
        self.package = stack.enter_context(patch.object(runner,'package',return_value={'case':{}}))
        stack.enter_context(patch.object(runner,'score',return_value={}))
        self.receipt = stack.enter_context(patch.object(runner.execution,'receipt'))

    def test_run_contention_including_archive_only(self):
        with GpuLease(self.root/'natural-run.lock'):
            for archive_only in (False,True):
                with self.assertRaisesRegex(RuntimeError,'run is busy'):
                    runner.run(archive_only)
        self.prepared.assert_not_called()
        self.receipt.assert_not_called()
        self.assertEqual(list(runner.ARCHIVE.iterdir()),[])
        self.assertEqual(len(list((self.root/'attempts').glob('*.json'))),2)

    def test_gpu_contention_then_owner_finishes(self):
        with GpuLease(self.gpu), self.assertRaisesRegex(RuntimeError,'gpu is busy'):
            runner.run()
        self.register.assert_not_called()
        self.package.assert_not_called()
        self.receipt.assert_not_called()
        self.assertEqual(list(runner.ARCHIVE.iterdir()),[])
        self.capture.side_effect = lambda *args: runner.save(runner.WORK/'natural-done.json',{'resources':{}})
        runner.run()
        self.capture.assert_called_once()
        self.assertEqual(self.receipt.call_args.args[3],'completed')
        self.assertTrue(runner.panel.read(runner.ARCHIVE/'conclusion.json')['executed_to_completion'])

    def test_owned_failure_is_archived(self):
        self.capture.side_effect = ValueError('isolated capture error')
        self.package.return_value = {}
        with self.assertRaises(SystemExit):
            runner.run()
        self.assertEqual(self.receipt.call_args.args[3],'failed')
        self.assertIn('isolated capture error', runner.panel.read(runner.ARCHIVE/'conclusion.json')['error'])


if __name__=='__main__':
    unittest.main()
