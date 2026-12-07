p=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\unaided_colour_unit_parameter_swap.py'
s=open(p,encoding='utf-8').read()
reps=[("r['D1']['p'] or 1.","pof(r['D1']['p'])"),("em['p'] or 1.","pof(em['p'])"),
      ("[always[k]['D1']['p'] or 1. for k in always]","[pof(always[k]['D1']['p']) for k in always]"),
      ("[full[k]['D1']['p'] or 1. for k in full]","[pof(full[k]['D1']['p']) for k in full]"),
      ("bhwa[f'B{x}:{g}']=e['p'] or 1.","bhwa[f'B{x}:{g}']=pof(e['p'])")]
for a,b_ in reps:
    assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b_)
# define pof before pass_d
anchor="def pass_d(e,th,rej=True):"
assert s.count(anchor)==1
s=s.replace(anchor,"def pof(p):\n    \"\"\"p-value for BH: None -> 1; an exact 0.0 must stay 0.0 (0.0 is falsy in Python).\"\"\"\n    return 1. if p is None else float(p)\n\n\n"+anchor)
# selftest: BH must reject an exact 0.0 and a pof check
a2="    assert d_power(.2,195)['ok'] and not d_power(.1,195)['ok']\n"
assert s.count(a2)==1
s=s.replace(a2,a2+"    assert pof(None)==1. and pof(0.0)==0.0 and pof(0.003)==0.003 and bh([0.0,0.9,0.9,0.9],.05)==[True,False,False,False]\n")
open(p,'w',encoding='utf-8',newline='').write(s)
import ast;ast.parse(s);print('patched')
