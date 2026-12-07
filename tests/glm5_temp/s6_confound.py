"""Read-only confound checks on run-ss287sjf: key-role balance, record-position balance, object-driven colour."""
import json, re
from collections import Counter, defaultdict
R = 'D:/AI2050/Ai2050-OpenOne'
W = R + '/tests/gpt5/result/routine-work/run-ss287sjf'
out = []
q = [json.loads(l) for l in open(W + '/questions.jsonl', encoding='utf-8').read().splitlines()]
c = {json.loads(l)['case_id']: json.loads(l) for l in open(W + '/case_results.jsonl', encoding='utf-8').read().splitlines()}
key_role = Counter(); pos_role = Counter(); colour_pos = Counter(); key_colour = Counter()
cur_first = Counter()
for x in q:
    t = x['text']
    m1 = re.findall(r'编号「(.)」对应「(.)」', t) or [(k, cc) for cc, k in re.findall(r'「(.)」存入「(.)」格', t)]
    kc = dict(m1)
    cur = (re.search(r'现行[栏列]用「(.)」', t) or re.search(r'「(.)」[栏列]为现行', t)).group(1)
    bak = (re.search(r'备选[栏列]用「(.)」', t) or re.search(r'「(.)」[栏列]为备选', t)).group(1)
    void = (re.search(r'作废[栏列]用「(.)」', t) or re.search(r'「(.)」[栏列]为作废', t)).group(1)
    key_role[('current', cur)] += 1; key_role[('backup', bak)] += 1; key_role[('void', void)] += 1
    order = [k for k, _ in m1]
    for i, k in enumerate(order):
        role = 'current' if k == cur else 'backup' if k == bak else 'void'
        pos_role[(i + 1, role)] += 1
        colour_pos[(i + 1, kc[k])] += 1
    key_colour[(cur, kc[cur])] += 1
out.append('key by role: ' + json.dumps({'%s=%s' % k: v for k, v in sorted(key_role.items())}, ensure_ascii=False))
out.append('record position by role: ' + json.dumps({'%s:%s' % k: v for k, v in sorted(pos_role.items())}, ensure_ascii=False))
out.append('record position by colour: ' + json.dumps({'%s:%s' % k: v for k, v in sorted(colour_pos.items())}, ensure_ascii=False))
out.append('current key by current colour: ' + json.dumps({'%s=%s' % k: v for k, v in sorted(key_colour.items())}, ensure_ascii=False))
# clause_order / record_order distribution
out.append('clause_order: ' + json.dumps(Counter(x['clause_order'] for x in q), ensure_ascii=False))
out.append('status_slot by instruction: ' + json.dumps(Counter((x['instruction'], x['status_slot']) for x in q).most_common(8), ensure_ascii=False))
# object-driven colour: per family share of green among single answers
fam = defaultdict(lambda: [0, 0, 0, 0])
objs = {}
for cid, r in c.items():
    x = next(v for v in q if v['case_id'] == cid)
    objs[x['family']] = x['obj']
    a = r['answer'].strip() if r['ended'] else None
    if a in ('绿', '蓝', '黄'):
        fam[x['family']][{'绿': 0, '蓝': 1, '黄': 2}[a]] += 1; fam[x['family']][3] += 1
shares = sorted((v[3] and v[0] / v[3], k, v) for k, v in fam.items())
out.append('families=%d' % len(fam))
out.append('green share among single answers per family: min=%.2f median=%.2f max=%.2f' % (shares[0][0], shares[len(shares) // 2][0], shares[-1][0]))
out.append('low 6: ' + json.dumps([(round(s, 2), objs[k], v) for s, k, v in shares[:6]], ensure_ascii=False))
out.append('high 6: ' + json.dumps([(round(s, 2), objs[k], v) for s, k, v in shares[-6:]], ensure_ascii=False))
out.append('families with >=1 single answer: %d' % sum(1 for s, k, v in shares if v[3]))
out.append('objects: ' + '、'.join(objs[k] for k in sorted(objs)))
open(R + '/tests/glm5_temp/_s6_confound.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('ok')
