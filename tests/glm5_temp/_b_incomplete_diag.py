import json, os, io
W = r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine-work\run-u8sulyjd'
R = r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine\run-u8sulyjd'
out = []
for d in (W, R):
    if os.path.isdir(d):
        for n in sorted(os.listdir(d)):
            p = os.path.join(d, n)
            out.append('%s\t%s\t%d' % (os.path.basename(d), n, os.path.getsize(p)))
    else:
        out.append('MISSING ' + d)
for n in ('archive-files.json', 'artifacts.json'):
    p = os.path.join(W, n)
    if os.path.exists(p):
        s = io.open(p, encoding='utf-8').read()
        out.append('--- %s (%d chars) ---' % (n, len(s)))
        out.append(s[:3000])
p = os.path.join(W, 'conclusion.json')
if os.path.exists(p):
    c = json.load(io.open(p, encoding='utf-8'))
    out.append('--- conclusion keys ---')
    for k, v in c.items():
        out.append('%s\t%d' % (k, len(json.dumps(v, ensure_ascii=False))))
    out.append('total chars\t%d' % len(io.open(p, encoding='utf-8').read()))
    for k in ('verdict', 'technical', 'power', 'positive_control', 'pos', 'nomination', 'graph', 'cross', 'archive_reason', 'formal'):
        if k in c:
            out.append('--- %s ---' % k)
            out.append(json.dumps(c[k], ensure_ascii=False)[:2500])
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b_incomplete_diag.txt', 'w', encoding='utf-8').write('\n'.join(out))
