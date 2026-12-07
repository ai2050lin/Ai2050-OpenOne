import io, json
from pathlib import Path
OUT = Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_strong_unit_community_v1')
c = json.loads((OUT / 'conclusion.json').read_text(encoding='utf-8'))
rep = []
for k in ('schema', 'method', 'technical_passed', 'positive_control_passed', 'synthetic', 'base', 'rules', 'gpu_seconds'):
    rep.append('%s: %s' % (k, json.dumps(c.get(k), ensure_ascii=False, indent=0)[:3000]))
g = c['groups']
rep.append('gp T2 after BH: %d/11; gm: %d/11; g5: %d/11' % (sum(g['B%d:gp' % b]['T2'] for b in range(27, 38)), sum(g['B%d:gm' % b]['T2'] for b in range(27, 38)), sum(g['B%d:g5' % b]['T2'] for b in range(27, 38))))
rep.append('gp T2 before BH (d>=.2 & lo>0): %s' % [b for b in range(27, 38) if g['B%d:gp' % b]['T2_bh']])
rep.append('gm T2 mean rc-r: %s' % [g['B%d:gm' % b]['T2_effect']['mean'] for b in range(27, 38)])
rep.append('gp T2 mean rc-r: %s' % [g['B%d:gp' % b]['T2_effect']['mean'] for b in range(27, 38)])
rep.append('g5 T2 mean rc-r: %s' % [g['B%d:g5' % b]['T2_effect']['mean'] for b in range(27, 38)])
rep.append('gp dm_rem mean by layer: %s' % [round(float(g['B%d:gp' % b]['T2_effect']['mean']), 3) for b in range(27, 38)])
rep.append('T4 pass: %s' % [k for k, v in g.items() if v['T4']])
rep.append('format_pass: %s' % [k for k, v in g.items() if v['format_pass']])
rep.append('T5: %s' % c['T5'])
gc = json.loads((OUT / 'grad-check.json').read_text(encoding='utf-8'))
rep.append('grad-check type %s len %s' % (type(gc).__name__, len(gc)))
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b_conc_keys.txt', 'w', encoding='utf-8').write('\n'.join(rep))
print('ok')
