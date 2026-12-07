import io, json
from pathlib import Path
c = json.loads(Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_strong_unit_community_v1\conclusion.json').read_text(encoding='utf-8'))
g = c['groups']; rep = []
for k, v in g.items():
    if v['T2'] or v['T4']:
        f = v['by_frame']; rep.append('%s frame0 %s frame1 %s | ccr %s | fmt d %s mean %s' % (k, f['0']['T2_mean'], f['1']['T2_mean'], v['colour_to_colour_rem'], v['format_effect']['d'], v['format_effect']['mean']))
rep.append('gp ccr range %s-%s' % (min(g['B%d:gp' % b]['colour_to_colour_rem'] for b in range(27, 38)), max(g['B%d:gp' % b]['colour_to_colour_rem'] for b in range(27, 38))))
rep.append('gp T3_vs_alone mean %s' % [g['B%d:gp' % b]['T3_vs_alone']['mean'] for b in range(27, 38)])
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b_frame_check.txt', 'w', encoding='utf-8').write('\n'.join(rep))
print('ok')
