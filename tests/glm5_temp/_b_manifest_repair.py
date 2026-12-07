"""Archive-only repair: remove the duplicated 'case_results.jsonl' entry from the manifest (the runner already declares it as core). No data file is touched."""
import hashlib, io, json, shutil
from pathlib import Path
W = Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine-work\run-u8sulyjd')
out = []
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name in ('archive-files.json', 'artifacts.json'):
    p = W / name
    shutil.copyfile(p, W / (name + '.bak'))
    spec = json.loads(p.read_text(encoding='utf-8'))
    seen = set(); files = []
    for e in spec['files']:
        if e['path'] in seen:
            out.append('%s: drop duplicate %s %s' % (name, e['path'], json.dumps(e, ensure_ascii=False)))
            continue
        seen.add(e['path']); files.append(e)
    out.append('%s: %d -> %d entries; sha before %s' % (name, len(spec['files']), len(files), sha(p)[:8]))
    with io.open(p, 'w', encoding='utf-8', newline='') as s:
        s.write(json.dumps(dict(schema='research_test_files.v1', files=files), ensure_ascii=False, separators=(',', ':')))
    back = json.loads(p.read_text(encoding='utf-8'))
    assert [e['path'] for e in back['files']] == [e['path'] for e in files]
    out.append('%s: sha after %s' % (name, sha(p)[:8]))
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b_manifest_repair.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('ok')
