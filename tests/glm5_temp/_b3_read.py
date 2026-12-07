import json
from pathlib import Path
R=Path(r'D:\AI2050\Ai2050-OpenOne')
c=json.loads((R/'tests/gpt5/result/unaided_colour_coefficient_confirm_v1/conclusion.json').read_text(encoding='utf-8'))
h=json.loads((R/'tests/gpt5/result/unaided_colour_coefficient_confirm_v1/head-nomination.json').read_text(encoding='utf-8'))
t=json.loads((R/'tests/gpt5/result/unaided_colour_coefficient_confirm_v1/technical.json').read_text(encoding='utf-8'))
out=[]
P=lambda *a: out.append(' '.join(str(x) for x in a))
P('VERDICT',json.dumps(c['verdict'],ensure_ascii=False))
P('TECH',json.dumps(c['technical'],ensure_ascii=False))
P('PC_E',json.dumps(c['positive_control_endpoint'],ensure_ascii=False))
P('VALID',json.dumps(c['donor_validity'],ensure_ascii=False))
for s in ('old','newobj','newphrase'):
    P('RES',s,json.dumps(c['residual_swap'][s],ensure_ascii=False))
for k,v in c['primary'].items():
    P('PRIMARY',k,json.dumps(v,ensure_ascii=False)[:700])
for k,v in c['persistent'].items():
    P('PERSIST',k,json.dumps({x:v[x] for x in ('D1','rate')},ensure_ascii=False))
P('PROFILE')
for k,v in c['single_layer_profile'].items():
    e=v['D1'];P('  ',k,'rr',v['rate']['rr'],'tr',v['rate']['tr'],'d',e.get('d'),'lo',e.get('lo'),'n',e.get('n'),'kl',v['kl_med'])
P('WIDE')
for k,v in c['wide'].items():
    P('  ',k,json.dumps(v,ensure_ascii=False)[:400])
P('FULL')
for s,v in c['full_vector'].items():
    for x,e in v.items():
        P('  ',s,x,'d',e.get('d'),'lo',e.get('lo'),'mean',e.get('mean'))
P('HEADS')
for s,v in c['heads'].items():
    P('  ',s,'effect',json.dumps(v['effect']),'colour',json.dumps(v['colour']),'dm_g',v['dm_med_g'],'dm_m',v['dm_med_m'],'kl_g',v['kl_med_g'],'kl_m',v['kl_med_m'])
    for i,x in enumerate(v['singles']):
        P('     single',i,json.dumps(x))
P('NOM',json.dumps(c['head_nomination'],ensure_ascii=False))
P('BASE',json.dumps(c['base'],ensure_ascii=False))
P('NEWOBJ_MERGED_RES39',json.dumps(c['newobj_merged_res39']))
P('POWER',json.dumps(c['power']),c['power_ok'])
(R/'tests/glm5_temp/_b3_read.txt').write_text(chr(10).join(out),encoding='utf-8')
