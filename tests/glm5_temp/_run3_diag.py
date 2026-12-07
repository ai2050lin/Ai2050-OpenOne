import io,json,os
W=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine-work\run-tz_ime5b'
R=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine\run-tz_ime5b'
T=r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp'
rv=json.load(io.open(R+r'\review.json',encoding='utf-8'))
out={'conclusion':rv.get('conclusion'),'log_tail':rv.get('log_tail')}
lg=[l for l in io.open(W+r'\output.log',encoding='utf-8',errors='replace').read().splitlines() if not l.startswith('{"stage"')]
out['output_log_tail']='\n'.join(lg[-30:])[-6000:]
if os.path.exists(W+r'\conclusion.json'):
    c=json.load(io.open(W+r'\conclusion.json',encoding='utf-8'));out['work_conclusion_keys']=sorted(c.keys());out['technical']=c.get('technical');out['verdict']=c.get('verdict');out['technical_failure']=c.get('technical_failure')
io.open(T+r'\_run3_diag.txt','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=1,default=str))
