import importlib.util
import sys
from time import monotonic

import torch as t

spec=importlib.util.spec_from_file_location('b',r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\unaided_colour_strong_unit_community.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
from kv_bf_q14 import Engine

qs=b.lines(b.FIXED/'questions.jsonl');sp=b.provisional_spec(qs);packs=b.prev.packets(qs)
archived={r['case_id']:r for r in b.lines(b.FIXED/'case_results.jsonl')}
report=[]
with b.GpuLease(),t.no_grad():
    tick=monotonic();m=b.bounded_engine(Engine)();report.append(dict(load=round(monotonic()-tick,1)))
    try:
        for rep in range(2):
            tick=monotonic();out=b.stage1(m,packs[0],sp,sp['choices'],archived,False)
            report.append(dict(rep=rep,seconds=round(monotonic()-tick,1),timing=out['info']['timing'],archive_exact=out['info']['archive_exact']))
    finally:
        m.close()
import io
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b_probe.txt','w',encoding='utf-8').write('\n'.join(str(x) for x in report))
