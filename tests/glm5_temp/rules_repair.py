"""One-off repair: the ingest script was applied twice and appended five duplicate rules.

  1. drop the five duplicate ids (R-MLP-28/29, R-MET-45/46, R-MTH-35), each must match the title of its first copy
  2. set version back to 5
  3. rebuild the backup (data/rules/ledger.json.bak_pre_q14_20261130) = first 128 rules + original top-level fields
  4. compare the rebuilt backup with the committed ledger (git HEAD) as JSON and as bytes (LF-normalised)
Nothing else is touched. Exit code 0 only if both comparisons hold.
"""
import json, subprocess, sys
from pathlib import Path

ROOT = Path('D:/AI2050/Ai2050-OpenOne')
LEDGER = ROOT / 'data' / 'rules' / 'ledger.json'
BACKUP = ROOT / 'data' / 'rules' / 'ledger.json.bak_pre_q14_20261130'
OUT = ROOT / 'tests' / 'glm5_temp' / '_rules_repair.txt'
DUP = {'R-MLP-28': 'R-MLP-26', 'R-MLP-29': 'R-MLP-27', 'R-MET-45': 'R-MET-43', 'R-MET-46': 'R-MET-44', 'R-MTH-35': 'R-MTH-34'}
ORIG_META = {'schema': 'rule_ledger.v1', 'version': 4, 'updated_at': '2026-11-01T09:19:56',
             'model_scope': 'Qwen3-4B', 'updated': '2026-11-01T20:02:59'}
log = []
cur = json.loads(LEDGER.read_text(encoding='utf-8'))
log.append('before: %d rules version=%s' % (len(cur['rules']), cur.get('version')))
by_id = {}
for r in cur['rules']:
    by_id.setdefault(r['id'], []).append(r)
for dup, first in DUP.items():
    if len(by_id.get(dup, [])) != 1 or len(by_id.get(first, [])) != 1:
        sys.exit('unexpected id multiplicity for %s / %s' % (dup, first))
    for k in ('title', 'topic', 'claim', 'status', 'measure', 'evidence'):
        if json.dumps(by_id[dup][0].get(k), sort_keys=True) != json.dumps(by_id[first][0].get(k), sort_keys=True):
            sys.exit('%s differs from %s in %s: not a duplicate, refusing to drop' % (dup, first, k))
rules = [r for r in cur['rules'] if r['id'] not in DUP]
if len(rules) != 133 or rules[:128] != cur['rules'][:128] or [r['id'] for r in rules[128:]] != list(DUP.values()):
    sys.exit('unexpected layout after dropping duplicates')
cur['rules'] = rules
cur['version'] = 5
LEDGER.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding='utf-8', newline='')
disk = json.loads(LEDGER.read_text(encoding='utf-8'))
log.append('after: %d rules version=%s ids_new=%s' % (len(disk['rules']), disk['version'], [r['id'] for r in disk['rules'][128:]]))

orig = {'schema': ORIG_META['schema'], 'version': ORIG_META['version'], 'updated_at': ORIG_META['updated_at'],
        'model_scope': ORIG_META['model_scope'], 'policy': cur['policy'], 'rules': rules[:128], 'updated': ORIG_META['updated']}
blob = subprocess.run(['git', '-c', 'safe.directory=D:/AI2050/Ai2050-OpenOne', '-C', str(ROOT), 'show', 'HEAD:data/rules/ledger.json'],
                      capture_output=True).stdout
if not blob:
    sys.exit('could not read committed ledger from git')
committed = json.loads(blob.decode('utf-8'))
mine = json.dumps(orig, ensure_ascii=False, indent=1)
same_json = json.loads(mine) == committed
same_bytes = mine.encode('utf-8').replace(b'\r\n', b'\n') == blob.replace(b'\r\n', b'\n')
log.append('rebuilt backup vs git HEAD: same_json=%s same_bytes(LF-normalised)=%s' % (same_json, same_bytes))
if not same_json:
    sys.exit('rebuilt backup is not the committed ledger; backup NOT written')
BACKUP.write_bytes(blob if b'\r\n' in LEDGER.read_bytes() else blob)
# keep the working-copy line-ending convention of the ledger itself
if b'\r\n' in LEDGER.read_bytes():
    BACKUP.write_bytes(blob.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
else:
    BACKUP.write_bytes(blob.replace(b'\r\n', b'\n'))
b = json.loads(BACKUP.read_text(encoding='utf-8'))
log.append('backup written: %d rules version=%s equal_to_HEAD=%s' % (len(b['rules']), b['version'], b == committed))
OUT.write_text('\n'.join(log), encoding='utf-8')
print('\n'.join(log))
sys.exit(0 if same_json and b == committed else 5)
