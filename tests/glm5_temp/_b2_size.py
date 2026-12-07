import json,sys
from pathlib import Path
REPO=Path(r'D:\AI2050\Ai2050-OpenOne')
sys.path[:0]=[str(REPO/'tests/gpt5'),str(REPO/'tests/glm5'),str(REPO)]
import unaided_colour_unit_parameter_swap as m
work=Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine-work\run-9u2ghpnl')
rec=Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine\run-9u2ghpnl')
spec=m.read(rec/'protocol.json')['analysis']['selection'];qs=m.lines(rec/'questions.jsonl')
rev=m.read(rec/'review.json')
out=[f"review status={rev['status']} archive_state={rev.get('archive_state')} stop_reason={rev.get('stop_reason')} archive_error={rev.get('archive_error')}"]
# run analysis pieces without the size assert: temporarily raise limit by measuring
import numpy as np
src=Path(m.SCRIPT).read_text(encoding='utf-8')
ns={'__file__':str(m.SCRIPT),'__name__':'measure'}
code=src.replace("<60000,'conclusion must stay under the 64 KB archive limit'","<10**9,'size'")
exec(compile(code,str(m.SCRIPT)+'#measure','exec'),ns)
c=ns['analyse'](work,spec,qs)
raw=json.dumps(c,ensure_ascii=False).encode('utf-8')
out.append(f'conclusion bytes={len(raw)} verdict={json.dumps(c["verdict"],ensure_ascii=False)}')
for k in ('groups','always','full','write','positive_control','rules','technical','base','power'):
    out.append(f'  {k}: {len(json.dumps(c[k],ensure_ascii=False).encode("utf-8"))}')
Path(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b2_size.txt').write_text('\n'.join(out),encoding='utf-8')
m.save(Path(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b2_conclusion_v2_measure.json'),c)
print('ok')
