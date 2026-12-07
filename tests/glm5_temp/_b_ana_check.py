import importlib.util
import json

spec=importlib.util.spec_from_file_location('b',r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\unaided_colour_strong_unit_community.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
qs=b.rehearsal_questions()
c=b.analyse(b.REH,b.provisional_spec(qs),qs)
pos=c['positive_control']
out=dict(verdict=c['verdict']['verdict'],technical_passed=c['technical_passed'],
    pos_own={g:{k:pos[g]['T2_own'][k] for k in ('n','objects','mean','sd','d','lo','hi','p')} for g in pos},
    g27={k:c['groups']['B27:gp'][k] for k in ('T2_effect','T4_effect','format_effect','T3_vs_alone')},size=len(json.dumps(c,ensure_ascii=False).encode('utf-8')))
open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b_ana_check.txt','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=1))
