import io,json,os,glob
T=r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp'
s=io.open(T+r'\_launch_log4.txt',encoding='utf-8',errors='replace').read()
lines=[l for l in s.splitlines() if not l.startswith('{"stage"')]
out=dict(n_chars=len(s),tail='\n'.join(lines[-25:])[-5000:])
O=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_layer_sparsity_v1'
for n in ('run-location.json',):
    p=os.path.join(O,n)
    out[n]=json.load(io.open(p,encoding='utf-8')) if os.path.exists(p) else 'missing'
if out['run-location.json']!='missing':
    rec=out['run-location.json']['record'];rv=json.load(io.open(os.path.join(rec,'review.json'),encoding='utf-8'))
    out['review']={k:rv.get(k) for k in ('status','returncode','elapsed_seconds','stop_reason','archive_state','server_run_id','scratch')}
    out['record_files']=sorted(os.listdir(rec))
    wk=rv.get('scratch')
    if wk and os.path.isdir(wk):out['work_files']=sorted(os.listdir(wk))
io.open(T+r'\_launch4_summary.txt','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=1))
