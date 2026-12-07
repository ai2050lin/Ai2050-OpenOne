import io,os,json
T=r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp'
s=io.open(T+r'\_launch_log4.txt',encoding='utf-8',errors='replace').read()
lines=[l for l in s.splitlines() if not l.startswith('{"stage"')]
# drop the giant preflight line but keep its head
short=[(l[:300]+' …[truncated]') if len(l)>900 else l for l in lines]
out={'tail':'\n'.join(short[-40:])[-7000:]}
W=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine-work\run-hvdmn6e9'
lg=[l for l in io.open(W+r'\output.log',encoding='utf-8',errors='replace').read().splitlines() if not l.startswith('{"stage"') and not l.startswith('{"split"')]
out['work_log_tail']='\n'.join(lg[-25:])[-5000:]
R=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine\run-hvdmn6e9'
rv=json.load(io.open(R+r'\review.json',encoding='utf-8'))
out['review_conclusion_keys']=sorted(rv.get('conclusion',{}).keys())
out['review_keys']=sorted(rv.keys())
io.open(T+r'\_run4_tail.txt','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=1))
