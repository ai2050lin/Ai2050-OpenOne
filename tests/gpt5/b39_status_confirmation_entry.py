"""Launch the hash-bound confirmation from the routine runner's relocated test.py."""
import argparse
import os
from pathlib import Path
import shutil

import b39_status_prospective as study
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest, file_sha


ACTUAL = study.OUT.parent/'status_margin_confirmation_v1'


def bind():
    study.checked_dir(ACTUAL,80*2**20,operation='冻结日常运行器入口')
    plan = study.prior.read(study.OUT/'proposal.json')
    receipt = study.prior.read(study.OUT/'server-receipt.json')
    assert receipt['readback_verified'] and plan['analysis']['selection']['source_hashes']==study.identities()
    assert digest(plan)==study.prior.read(study.OUT/'conclusion.json')['plan_sha256']
    binding = dict(proposal_sha256=digest(plan),preparation_run=study.PREP,preparation_receipt=receipt['receipt_sha256'],
        measurement_sources_sha256=plan['acquisition']['code_sha256'],routine_entry_sha256=file_sha(Path(__file__)))
    plan['entrypoint_sha256']=plan['acquisition']['entrypoint_sha256']=binding['routine_entry_sha256']
    plan['acquisition']['code_sha256']=digest(binding)
    plan['execution_binding']=binding
    save(ACTUAL/'routine-protocol.json',plan)
    print('bound routine entry',digest(plan))


def measure():
    work = Path(os.environ['AI2050_TEST_WORK_DIR'])
    files = [('proposal.json','protocol'),('predictions.private.jsonl','derived'),('server-receipt.json','reproducibility')]
    members = []
    for name,role in files:
        dest = 'preparation-receipt.json' if name=='server-receipt.json' else name
        shutil.copyfile(study.OUT/name,work/dest)
        members.append(dict(path=dest,role=role,retention='core'))
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=members))
    try:
        study.measure()
    except (Exception,KeyboardInterrupt) as exc:
        rows = work/'case_results.jsonl'
        if not rows.exists():
            rows.touch()
        save(work/'conclusion.json',dict(executed_to_completion=False,cases=len(study.prior.lines(rows)),
            error=type(exc).__name__+': '+str(exc),intervention=False))
        raise


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('bind','measure'))
    if parser.parse_args().action=='bind':
        bind()
    else:
        measure()
