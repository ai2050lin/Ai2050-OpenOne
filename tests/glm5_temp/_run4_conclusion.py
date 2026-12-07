import io,json,os
T=r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp'
R=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine\run-hvdmn6e9'
W=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine-work\run-hvdmn6e9'
rv=json.load(io.open(R+r'\review.json',encoding='utf-8'))
out={'archive_error':rv.get('archive_error'),'status':rv.get('status'),'archive_state':rv.get('archive_state')}
c=json.load(io.open(W+r'\conclusion.json',encoding='utf-8'))
out['technical']={k:v for k,v in c['technical'].items() if k!='per_packet'}
out['technical_passed']=c['technical_passed'];out['base']=c['base'];out['verdict']=c['verdict'];out['joint']=c['joint'];out['groups']=c['groups']
out['mass_profile']=c['mass_profile'];out['power']=c.get('power')
io.open(T+r'\_run4_conclusion_a.txt','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=1))
io.open(T+r'\_run4_subgroups.txt','w',encoding='utf-8').write(json.dumps(c['subgroups'],ensure_ascii=False,indent=0))
