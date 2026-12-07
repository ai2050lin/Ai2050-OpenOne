import hashlib, os
from pathlib import Path

out = []
p = Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\unaided_colour_coefficient_confirm.py')
out.append('script sha256=' + hashlib.sha256(p.read_bytes()).hexdigest())
R = Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_coefficient_confirm_v1')
out.append('result files=%d bytes=%.1f MB' % (len(os.listdir(R)), sum((R / f).stat().st_size for f in os.listdir(R)) / 1e6))
W = Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine-work\run-ib6yequn')
tot = 0
cnt = 0
for root, dirs, files in os.walk(W):
    for f in files:
        cnt += 1
        tot += os.path.getsize(os.path.join(root, f))
out.append('work files=%d bytes=%.1f MB' % (cnt, tot / 1e6))
out.append('work tmp entries=' + ' '.join(sorted(os.listdir(W / 'tmp'))[:20]) if os.path.isdir(W / 'tmp') else 'no tmp')
T = Path(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp')
out.append('left=' + ' '.join(sorted(n for n in os.listdir(T) if n.startswith('_b2_') or n.startswith('_b3_') or n.startswith('_clean'))))
Path(T / '_clean_tmp.txt').write_text(chr(10).join(out), encoding='utf-8')
print('done')
