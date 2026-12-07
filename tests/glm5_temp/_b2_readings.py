import json
from pathlib import Path
c=json.loads(Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_unit_parameter_swap_v2\conclusion.json').read_text(encoding='utf-8-sig'))
L=[]
L.append('TECH '+json.dumps(c['technical'],ensure_ascii=False))
L.append('POS '+json.dumps(c['positive_control'],ensure_ascii=False))
L.append('GROUPS: key | D1 mean d lo p | SM mean d lo | rate rr tr tt rt | dm own/rival/third/mixed | cw rival/third | W agree/matched/perm d | flags')
for k,g in c['groups'].items():
    e=g['D1'];s=g['SM'];w=g['W'];r=g['rate'];d=g['dm_med']
    L.append(f"{k} | {e['mean']} {e['d']} {e['lo']} {e['p']} n={e['n']} | {s['mean']} {s['d']} {s['lo']} | rr {r['rr']} tr {r['tr']} tt {r['tt']} rt {r['rt']} | {d.get('own')} {d.get('rival')} {d.get('third')} {d.get('mixed')} | cw {g['colour_rate'].get('rival')}/{g['colour_rate'].get('third')} | W {w['agree']} {w['matched']} {w['perm']} eff {w['effect']['mean']} {w['effect']['d']} {w['effect']['lo']} | S{g['T-S']} M{g['T-SM']} W{g['T-W']} | D2d {g['D2_d']} marg {g['margin_d']} {g['margin_lo']}")
L.append('ALWAYS: key | D1 mean d lo | pass | rate rr tr tt | dm rival/third/mixed')
for k,g in c['always'].items():
    e=g['D1'];r=g['rate'];d=g['dm_med'];L.append(f"{k} | {e['mean']} {e['d']} {e['lo']} n={e['n']} | {g['pass']} | rr {r['rr']} tr {r['tr']} tt {r['tt']} | {d.get('rival')} {d.get('third')} {d.get('mixed')}")
L.append('FULL: key | D1 mean d lo | pass | rate rr tr tt rt | dm own/rival/third/mixed | colour rate own/rival/third/mixed')
for k,g in c['full'].items():
    e=g['D1'];r=g['rate'];d=g['dm_med'];w=g['colour_rate'];L.append(f"{k} | {e['mean']} {e['d']} {e['lo']} n={e['n']} | {g['pass']} | rr {r['rr']} tr {r['tr']} tt {r['tt']} rt {r['rt']} | {d['own']} {d['rival']} {d['third']} {d['mixed']} | {w['own']} {w['rival']} {w['third']} {w['mixed']}")
L.append('WRITE: '+json.dumps(c['write'],ensure_ascii=False))
Path(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b2_readings.txt').write_text('\n'.join(L),encoding='utf-8')
print('ok')
