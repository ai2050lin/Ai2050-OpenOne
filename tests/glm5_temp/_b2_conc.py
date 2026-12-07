import json
from pathlib import Path
OUT=Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_unit_parameter_swap_v1')
c=json.loads((OUT/'conclusion.json').read_text(encoding='utf-8-sig'))
print('VERDICT',json.dumps(c['verdict'],ensure_ascii=False))
print('TECH',json.dumps(c['technical'],ensure_ascii=False))
print('POS',json.dumps(c['positive_control'],ensure_ascii=False))
print('BASE',json.dumps(c['base'],ensure_ascii=False))
print('GROUPS')
for k,g in c['groups'].items():
    e=g['D1'];s=g['SM'];w=g['W']
    print(k,'D1',e['mean'],e['d'],e['lo'],e['p'],'| SM',s['mean'],s['d'],s['lo'],'| rate',g['rate'],'| dm',g['dm_med'],'| W',w['agree'] if w else None,w['matched'] if w else None,w['perm'] if w else None,w['effect']['d'] if w else None,'| flags',g['T-S'],g['T-SM'],g['T-W'],'| D2 d',g['D2_d'],'marg',g['margin_d'],g['margin_lo'],'| cw',g['colour_rate'])
print('ALWAYS')
for k,g in c['always'].items():
    e=g['D1'];print(k,e['mean'],e['d'],e['lo'],g['pass'],g['rate'],g['dm_med'])
print('FULL')
for k,g in c['full'].items():
    e=g['D1'];print(k,e['mean'],e['d'],e['lo'],g['pass'],g['rate'],g['dm_med'],g['colour_rate'])
print('WRITE',json.dumps(c['write'],ensure_ascii=False)[:3000])
