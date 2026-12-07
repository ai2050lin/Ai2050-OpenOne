import io, json, subprocess, sys
sys.stdout.reconfigure(encoding='utf-8')
p = r'D:\AI2050\Ai2050-OpenOne\research\gpt5\docs\AGI_GPT5_MEMO.md'
lines = io.open(p, encoding='utf-8').read().splitlines()
hits = [(i + 1, l) for i, l in enumerate(lines) if l.startswith('## Phase 3766')]
out = ['headings 3766: %s' % hits]
out.append('line 22393: %s' % lines[22392])
r = subprocess.run([r'D:\AI2050\Ai2050-OpenOne\.venv\Scripts\python.exe', '-B', '-X', 'utf8', r'D:\AI2050\Ai2050-OpenOne\tools\memo_phase.py', 'check'], capture_output=True, text=True, encoding='utf-8')
j = json.loads(r.stdout)
out.append('check exit %s max_phase %s' % (r.returncode, j['max_phase']))
out.append('3766 collisions: %s' % json.dumps(j['collisions_same_number_different_content'].get('3766'), ensure_ascii=False))
for f in (r'D:\AI2050\Ai2050-OpenOne\research\glm5\docs\AGI_GLM5_MEMO.md', r'D:\AI2050\Ai2050-OpenOne\research\glm5\docs\AGI_GPT5_MEMO.md'):
    ls = io.open(f, encoding='utf-8').read().splitlines()
    i = [k for k, l in enumerate(ls) if l.startswith('## Phase 3766')]
    out.append('%s -> %s' % (f[-40:], ls[i[0]:i[0] + 4] if i else 'MISSING'))
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_memo_verify4.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('done')
