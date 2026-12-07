import importlib.util, sys, json, collections
sys.argv=['x']
spec=importlib.util.spec_from_file_location('m',r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\unaided_colour_coefficient_confirm.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
names=m.arm_names(m.fake_heads())
c=collections.Counter(n.split(':')[0] for n in names[1:])
out=[f'total names={len(names)} arms={len(names)-1}',f'by prefix={dict(c)}',
     f'sw1 per stratum/fold={len([n for n in names if n.startswith("sw1:") and n.endswith(":0:old")])}',
     f'shards per stratum={dict(collections.Counter(n.split(":")[-1] for n in names if n.startswith("sw1")))}']
qs=m.materials();packs=m.packets(qs)
rows=[len(p['rows']) for p in packs]
out.append(f'packets={len(packs)} rows total={sum(rows)} max={max(rows)} old packets={sum(p["stratum"]=="old" for p in packs)}')
old=[p for p in packs if p['stratum']=='old']
out.append(f'old packet keys={list(old[0].keys())}')
out.append(f'old packets with repeat-check last: {old[-1]["rows"]} real={old[-1]["real"]}')
from pathlib import Path
Path(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b3_arms.txt').write_text(chr(10).join(out),encoding='utf-8')
