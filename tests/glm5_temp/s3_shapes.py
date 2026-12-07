"""Read-only: show record shapes of run-ss287sjf and the frozen prediction readback (keys + one example each)."""
import json, os
R = 'D:/AI2050/Ai2050-OpenOne'
W = R + '/tests/gpt5/result/routine-work/run-ss287sjf'
out = []
def shape(o, depth=0, maxdepth=3):
    if isinstance(o, dict):
        if depth >= maxdepth:
            return '{...%d keys}' % len(o)
        return {k: shape(v, depth + 1, maxdepth) for k, v in o.items()}
    if isinstance(o, list):
        return ['list len=%d' % len(o)] + ([shape(o[0], depth + 1, maxdepth)] if o else [])
    if isinstance(o, str):
        return 'str:' + (o[:60] + ('…' if len(o) > 60 else ''))
    return o
for name in ('case_results.jsonl', 'paired-scores.jsonl'):
    lines = open(W + '/' + name, encoding='utf-8').read().splitlines()
    out.append('=== %s rows=%d' % (name, len(lines)))
    out.append(json.dumps(shape(json.loads(lines[0])), ensure_ascii=False, indent=1)[:3500])
for name in ('conclusion.json', 'artifacts.json', 'server-receipt.json', 'freeze-receipt.json', 'balance.json'):
    p = W + '/' + name
    if os.path.isfile(p):
        d = json.load(open(p, encoding='utf-8'))
        out.append('=== %s' % name)
        out.append(json.dumps(shape(d, maxdepth=2), ensure_ascii=False, indent=1)[:3000])
q = open(W + '/questions.jsonl', encoding='utf-8').read().splitlines()
out.append('=== questions.jsonl rows=%d' % len(q))
out.append(json.dumps(shape(json.loads(q[0])), ensure_ascii=False, indent=1)[:1500])
fr = R + '/tests/gpt5/result/role_permutation_switch_v1/freeze-readback.json'
if os.path.isfile(fr):
    d = json.load(open(fr, encoding='utf-8'))
    out.append('=== freeze-readback.json')
    out.append(json.dumps(shape(d, maxdepth=3), ensure_ascii=False, indent=1)[:5000])
open(R + '/tests/glm5_temp/_s3_shapes.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('ok')
