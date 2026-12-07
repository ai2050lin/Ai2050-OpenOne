import io, json
from pathlib import Path
OUT = Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_strong_unit_community_v1')
p = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
rep = []
def walk(o, path):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ('choices', 'halves', 'layers', 'colors', 'thresholds'):
                rep.append('%s.%s = %s' % (path, k, json.dumps(v, ensure_ascii=False)[:300]))
            walk(v, path + '.' + k)
    elif isinstance(o, list):
        for i, v in enumerate(o[:3]):
            walk(v, path + '[%d]' % i)
walk(p, 'protocol')
import hashlib
rep.append('script sha now: %s' % hashlib.sha256(Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\unaided_colour_strong_unit_community.py').read_bytes()).hexdigest())
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b_proto_keys.txt', 'w', encoding='utf-8').write('\n'.join(rep))
print('ok')
