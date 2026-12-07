import io,json,os,re
F=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine-work\run-a14e8pwn'
T=r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp'
out={}
p=json.load(io.open(F+r'\protocol.json',encoding='utf-8'))
sel=p['analysis']['selection']
out['fixed_selection_keys']=sorted(sel.keys())
out['fixed_units']=sel.get('units')
for k in sel:
    if k not in ('units','choices','colors','cases'):out['sel_'+k]=json.dumps(sel[k],ensure_ascii=False)[:1500]
out['fixed_method']=p.get('method')
# archived case_results structure
with io.open(F+r'\case_results.jsonl',encoding='utf-8') as f:
    first=json.loads(f.readline())
out['case_first']=json.dumps(first,ensure_ascii=False)[:1500]
# archived script: find how units were applied
s=io.open(F+r'\test.py',encoding='utf-8',errors='replace').read()
out['script_name_hint']=p.get('entrypoint') or p.get('script')
hits=[m.start() for m in re.finditer(r"units|'36'|\"36\"|b36|archive_arms|arms",s)]
out['script_len']=len(s);out['n_hits']=len(hits)
snips=[]
for m in re.finditer(r"\n[^\n]*(units|\['36'\]|\[\"36\"\]|ablat|zero_units|masked)[^\n]*",s):
    snips.append(s[max(0,m.start()-200):m.start()+400])
out['snippets']=snips[:6]
io.open(T+r'\_fixed_probe.txt','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=1))
