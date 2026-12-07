p=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\unaided_colour_unit_parameter_swap.py'
s=open(p,encoding='utf-8').read()
lines=s.split('\n')
out=[]
for i,l in enumerate(lines):
    if 'row=lambda' in l:
        out.append(repr(l))
open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b2_line.txt','w',encoding='utf-8').write('\n'.join(out))
