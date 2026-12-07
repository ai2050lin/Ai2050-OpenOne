import io,re
T=r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp'
s=io.open(T+r'\_rehearsal_log2.txt',encoding='utf-8',errors='replace').read()
lines=[l for l in s.splitlines() if not l.startswith('{"stage"')]
keep=[l for l in lines if not l.startswith('{"split"')]
io.open(T+r'\_rehearsal_err.txt','w',encoding='utf-8').write('\n'.join(keep)[-5000:])
