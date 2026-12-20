"""Execute the frozen P4451 comparison once locally. No registration, upload or model."""
import p4451_compare as experiment
import p4450_guard_local as parent
from p4443_restore import file_sha, read, save, need, check_write
from pathlib import Path
import argparse
import shutil
import traceback

ROOT = experiment.BASE / 'p4452'
DEST = ROOT / 'pending'
PF = experiment.OUT / 'check-1797620923349196300.json'
PRE = 'check-aed5c71fd5d3a347f68e8ec6e931aa74'
ORIGIN = parent.DEST
SOURCE = experiment.prior.SOURCE
CODE = list(dict.fromkeys([*experiment.CODE, *parent.CODE, Path(__file__).resolve()]))
NOTE = ('User authorized this frozen analysis on local CPU and instructed skipping centre archiving. '
        'Existing development rows only. No registration, new measurement, model edit or independent review.')


def inputs():
    need(file_sha(experiment.PLAN) == '47287e04cb7d66e08e0386cdb5c6093425bd8f6b80d620d183dc879b7fd8a93c',
         'P4451 plan drift')
    need(file_sha(PF) == '8dfd98774318472d06b14471e046d0bd7c114eed79d8bfd2584e9c6fe5391143',
         'P4451 preflight drift')
    plan = read(experiment.PLAN)
    experiment.checks(plan, read(PF), PRE)
    p = parent.plan()
    need(p == read(parent.PLAN), 'parent plan')
    source = parent.verify_inputs(p)
    need(source == read(ORIGIN / 'reproducibility.json')['source'], 'parent input drift')
    audit = parent.BASE / 'verification.json'
    need(file_sha(audit) == 'bced46d4252888ff70727b6789077d8480a79e3080f9808f59b77459d5670335',
         'P4450 verification drift')
    v = read(audit)
    need(v['verified_joint'] == v['verified_single'] == 960 and v['p4441_identical'] == 60
         and v['summary_sha256'] == file_sha(parent.BASE / 'summary.json'), 'prior verification')
    index = ORIGIN / 'local-index.json'
    need(file_sha(index) == read(experiment.FIXED)['development_index'] == v['index_sha256'], 'parent index')
    idx = read(index)
    need(idx['state'] == 'completed' and idx['files'] == parent.inventory(ORIGIN), 'parent files')
    need(file_sha(ORIGIN / 'questions.json') == file_sha(SOURCE / 'questions.json') ==
         plan['dataset']['content_sha256'], 'question identity')
    return plan, dict(source=source, parent_index_sha256=file_sha(index), verification_sha256=file_sha(audit),
                      environment=experiment.prior.runtime_identity(), preflight_id=PRE, preflight_sha256=file_sha(PF),
                      plan_sha256=file_sha(experiment.PLAN), scripts={f.name: file_sha(f) for f in CODE})


def execute():
    need(not DEST.exists() and not (experiment.OUT / 'audit').exists(), 'prior attempt or formal run')
    check_write(DEST, 512 * 2**20)
    plan, identity = inputs()
    need(len(identity['scripts']) == len(CODE), 'script name collision')
    DEST.mkdir(parents=True)
    started = parent.now()
    state, report = 'failed', {}
    try:
        tick = experiment.timer(DEST, 1800)
        tick('solve', 0)
        save(DEST / 'reproducibility.json', dict(**identity, started=started, scope=NOTE, run_id=None))
        for f in [*CODE, SOURCE / 'questions.json']:
            shutil.copyfile(f, DEST / f.name)
            need(file_sha(DEST / f.name) == file_sha(f), 'copy drift')
        shutil.copyfile(PF, DEST / 'preflight.json')
        shutil.copyfile(experiment.PLAN, DEST / 'protocol.json')
        report = experiment.audit(DEST, ORIGIN, SOURCE, plan, tick)
        need(report['cases'] == 60 and len(report['primary']) == 2, 'incomplete comparison')
        need((plan, identity) == inputs(), 'input change during comparison')
        report.update(verified_rows=60 * 248, new_optimizations=120, new_acquisitions=0, weights_changed=False,
                      scope=NOTE, limits=experiment.RULE)
        state = 'completed'
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, TimeoutError)):
            state = 'interrupted'
        report.update(error=traceback.format_exc())
        raise
    finally:
        save(DEST / 'conclusion.json', report)
        save(DEST / 'local-index.json', dict(started=started, ended=parent.now(), state=state, scope=NOTE,
             run_id=None, files=parent.inventory(DEST)))
        print(state, report.get('methods'), report.get('primary'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['local'])
    parser.add_argument('--preflight-id', required=True, choices=[PRE])
    parser.parse_args()
    execute()
