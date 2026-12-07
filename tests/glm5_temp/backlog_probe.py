# -*- coding: utf-8 -*-
"""只读探针：积压清单每条的清单角色、核心件缺口、本地已有回执。输出写文件。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared.dist_protocol.test_archive import CORE_ROLES

plan = json.loads((ROOT / 'tests/glm5/result/archive_backlog_plan_20261130.json').read_text(encoding='utf-8'))
out = []
for r in plan:
    if 'class' not in r or r['class'] == 'unrecoverable':
        out.append('%s %s %s' % (r['record'], r.get('class'), r.get('missing')))
        continue
    rec = ROOT / 'tests' / r['suite'] / 'result' / 'routine' / r['record']
    review = json.loads((rec / 'review.json').read_text(encoding='utf-8-sig'))
    work = Path(review['scratch'])
    mf = work / 'archive-files.json'
    spec = json.loads(mf.read_text(encoding='utf-8-sig'))
    files = spec['files']
    roles = sorted({f['role'] for f in files if f['retention'] != 'scratch'})
    names = [f['path'] for f in files]
    receipt = rec / 'server-receipt.json'
    rc = json.loads(receipt.read_text(encoding='utf-8-sig')) if receipt.is_file() else None
    rp = work / 'server-receipt.json'
    rc2 = json.loads(rp.read_text(encoding='utf-8-sig')) if rp.is_file() else None
    res = work / 'reproducibility.json'
    rs = json.loads(res.read_text(encoding='utf-8-sig')) if res.is_file() else {}
    out.append('%s [%s] %s bytes=%.0fMiB' % (r['record'], r['class'], r['archive_state'], r['bytes'] / 2**20))
    out.append('   scratch=%s' % work)
    out.append('   roles=%s' % roles)
    out.append('   missing_core=%s' % sorted(CORE_ROLES - set(roles)))
    out.append('   names=%s' % names)
    out.append('   record_receipt=%s' % ({'state': rc.get('archive_state'), 'missing': rc.get('missing_core_roles'),
                                        'n': len(rc.get('artifacts', []))} if rc else None))
    out.append('   work_receipt=%s' % ({'state': rc2.get('archive_state'), 'missing': rc2.get('missing_core_roles'),
                                       'n': len(rc2.get('artifacts', []))} if rc2 else None))
    out.append('   review keys=%s' % sorted(review.keys()))
    out.append('   review.status=%s stop_reason=%r returncode=%r server_run_id=%s' % (
        review.get('status'), review.get('stop_reason'), review.get('returncode'), review.get('server_run_id')))
    out.append('   repro.stop_reason=%r returncode=%r' % (rs.get('stop_reason'), rs.get('returncode')))
(ROOT / 'tests/glm5_temp/_backlog_probe.txt').write_text('\n'.join(out), encoding='utf-8', newline='')
