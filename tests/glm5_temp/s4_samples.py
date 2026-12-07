"""Read-only: one full question, its pair outputs, predictions.private sample, conclusion frame block."""
import json
R = 'D:/AI2050/Ai2050-OpenOne'
W = R + '/tests/gpt5/result/routine-work/run-ss287sjf'
out = []
q = [json.loads(l) for l in open(W + '/questions.jsonl', encoding='utf-8').read().splitlines()]
c = [json.loads(l) for l in open(W + '/case_results.jsonl', encoding='utf-8').read().splitlines()]
out.append(json.dumps(q[0], ensure_ascii=False, indent=1))
out.append(json.dumps(q[1], ensure_ascii=False, indent=1)[:1200])
for r in c[:2]:
    r = dict(r); r.pop('input_sha256', None)
    out.append(json.dumps(r, ensure_ascii=False))
# an instruction=1 example
q1 = next(x for x in q if x['instruction'] == 1 and x['frame'] == '登记簿')
c1 = [r for r in c if r['pair_id'] == q1['pair_id']]
out.append('--- instruction=1 登记簿')
out.append(json.dumps(q1, ensure_ascii=False, indent=1)[:1500])
for r in c1:
    out.append(json.dumps({k: r.get(k) for k in ('case_id', 'status', 'answer', 'tokens', 'ended', 'correct')}, ensure_ascii=False))
q2 = next(x for x in q if x['instruction'] == 1 and x['frame'] == '抽屉卡')
out.append('--- instruction=1 抽屉卡 text: ' + q2['text'])
for r in c:
    if r['pair_id'] == q2['pair_id']:
        out.append(json.dumps({k: r.get(k) for k in ('case_id', 'status', 'answer', 'tokens', 'ended', 'correct')}, ensure_ascii=False))
# answer value distribution
from collections import Counter
out.append('answer values: ' + json.dumps(Counter(r['answer'] for r in c).most_common(30), ensure_ascii=False))
out.append('ended x answer: ' + json.dumps(Counter((r['ended'], r['answer'] if len(r['answer']) <= 3 else 'LONG') for r in c).most_common(20), ensure_ascii=False))
p = open(W + '/predictions.private.jsonl', encoding='utf-8').read().splitlines()
out.append('predictions rows=%d' % len(p))
for l in p[:3]:
    out.append(l[:1500])
out.append('keys: ' + ','.join(sorted(set(json.loads(p[0]).keys()))))
d = json.load(open(W + '/conclusion.json', encoding='utf-8'))
out.append(json.dumps(d['frames']['登记簿'], ensure_ascii=False)[:5000])
open(R + '/tests/glm5_temp/_s4_samples.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('ok')
