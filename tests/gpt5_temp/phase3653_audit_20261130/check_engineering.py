"""Rerun the two engineering suites and observe two uncovered archive recovery paths locally."""
import json
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root))
from deploy.storage_policy import checked_dir
out=checked_dir(root/"tests/gpt5/result/phase3653_audit_20261130",128*2**20)
scratch=checked_dir(Path(__file__).parent/"isolated-engineering",128*2**20)
tempfile.tempdir=str(scratch)
for k in list(os.environ):
    if k.startswith("AI2050_"): del os.environ[k]
os.environ.update(TMP=str(scratch),TEMP=str(scratch),AI2050_DIST_DIR=str(scratch/"dist"),
                  AI2050_RESEARCH_DIR=str(scratch/"research"),AI2050_NATIVE_DIR=str(scratch/"native"),
                  AI2050_SNAPSHOT_DISABLE="1")
from tests.glm5 import test_archive_backlog as archive, test_memo_phase as memo
archive.TEMP=scratch
res={}
with (out/"engineering.log").open("w",encoding="utf-8") as stream:
    for module in (archive,memo):
        suite=unittest.defaultTestLoader.loadTestsFromModule(module)
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        res[module.__name__]={"ran":result.testsRun,"passed":result.wasSuccessful(),"skipped":len(result.skipped)}
        assert result.wasSuccessful()
case=archive.ArchiveBacklogTests("test_core_only_uploads_everything_except_heavy_fields")
case.setUp()
try:
    case.test_core_only_uploads_everything_except_heavy_fields()
    res["after_core_only"]={"large_file_in_server_manifest":any(a["name"]=="big.bin" for a in case.store.get("routine-big")["final"]["artifacts"]),
                            "second_plan_records":[r["record"] for r in archive.tool.plan(2*2**20)]}
    record, work, _=case.make("readback",archive.FULL)
    case.register("routine-readback")
    case.finalize_on_server("routine-readback",work,archive.FULL,"completed")
    request=case.request
    def unavailable_object(path,*args,**kwargs):
        response=request(path,*args,**kwargs)
        if path.endswith("/receipt?verify=true"):
            response.update(readback_verified=False,cleanup_allowed=False)
        return response
    with patch.object(case,"request",unavailable_object):
        sync_exit=archive.tool.retry(archive.tool.plan(2*2**20),case.args(only=["readback"]))
    res["sync_with_negative_readback"]={"local_state":archive.tool.load(record/"review.json")["archive_state"],
        "retry_exit":sync_exit,
        "listed_next_time":any(r["record"]=="readback" for r in archive.tool.plan(2*2**20))}
finally:
    case.tearDown()
res["fixture_root"]=str(scratch)
res["directories_remaining"]=sum(p.is_dir() for p in scratch.iterdir())
(out/"engineering.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
print(res)
