from p4712_score import *
def load(tag):
    return [read(R/f'{tag}_{s}.json')for s in ['causal','predict','letters','diagnostics','sources']]
def point(q,n=2):
    return f'{q[0]:.{n}f}'
def fmt(q,m=1,n=2):
    return f'{m*q[0]:.{n}f} [{m*q[1]:.{n}f}, {m*q[2]:.{n}f}]'
def show(items):
    return ' | '+' | '.join(map(str,items))+' |'
def tables():
    z=[load(tag)for tag in MODELS]
    def table(labels,fn):
        return '\n'.join([show(['指标','Qwen','GLM','Llama']),show(['---']*4)]+[show([n]+[fn(k,*t0)for t0 in z])for k,n in labels])
    bhe=[('n','两偏好异色组'),('stableN','两种单问稳定的异色组'),('main','组别作用扣去无竞争基线'),('stable','限稳定子组'),('raw','提示仍用原词'),('nearMinusRaw','近义减原词'),('posDelta','第一目标在前减在后')]
    b=table(bhe,lambda k,c,*t:fmt(c['diff'][k])if isinstance(c['diff'][k],list)else c['diff'][k])
    b+='\n'+show(['冲突题目标、首物、其余']+[' / '.join(map(str,[*c['conflictCounts'][0],2*c['diff']['n']-sum(c['conflictCounts'][0])])) for c,*_ in z])
    b+='\n'+show(['排除首物后净首选率，百分点']+[fmt(c['net']['conflict'],100,1)for c,*_ in z])
    for i,key in enumerate(['原词','近义']):
        b+='\n'+show(['无竞争双向净首选率，'+key+'，百分点']+[fmt(c['net']['clean'][i],100,1)for c,*_ in z])
    b+='\n'+show(['行为联合门']+['过'if c['gate']else'未过'for c,*_ in z])
    rescue=table([('same','同词换物'),('lex','同时换词族与物'),('frame','仅换句式'),('joint','同时换物、词族与句式'),('noise','打乱方向')],lambda k,c,*_:fmt(c['rescue'][k]['R'],100,1))
    rescue+='\n'+show(['三换胜乱序的增量']+[fmt(c['rescue']['joint']['overNoise'],100,1)for c,*_ in z])
    rescue+='\n'+show(['中点误差能量 / 原路径能量 %']+[fmt(c['midScale'],100,3)for c,*_ in z])
    rescue+='\n'+show(['只换 K 的自然改答数 / 640']+[c['swapB']for c,*_ in z])
    for i,name in enumerate(['原词竞争','近义竞争']):
        rescue+='\n'+show([name+'组别分差，原始 → 换 K']+[point(d['native'][i],3)+' → '+point(d['swapped'][i],3)for c,p,l,d,_ in z])
    rescue+='\n'+show(['钳 Q 相对放开 Q 的作用投影']+[fmt(d['clamp'])for c,p,l,d,_ in z])
    parts={'early':'B0–7 直读','mark':'B8–25 直读','rest':'B8–25 其余前缀','all':'B8–25 两路联合','I':'两路交互'}
    origin=table([((field,k),field+' · '+v)for field in ['K','A']for k,v in parts.items()],lambda pair,c,p,l,d,s:fmt(s[pair[0]][pair[1]]['proj'],100,1))
    for nm in ['from8','from14']:
        origin+='\n'+show(['A · 仅换提示 hs'+nm[4:]]+[fmt(s['A'][nm]['proj'],100,1) for *_,s in z])
    nums=['early0','early8','early14','lex14','cell']
    fields={'K':'提示 K 差','S':'QK 匹配差','P':'注意力份额差','W':'写入长度','signed':'有符号写入','route':'路径差 A','B':'自然起点'}
    pred=table(fields.items(),lambda k,c,p,*_:' / '.join(f"{p[k]['by'][j]['R'][0]*100:.1f}"for j in nums))
    pred+='\n'+show(['自然赢家一致 / 1280']+[p['winner']['early14']for c,p,*_ in z])
    pred+='\n'+show(['原模型、预测器换指改答对数 / 640']+[str(l['winner']['changed'])+' / '+str(l['winner']['predChanged'])for c,p,l,*_ in z])
    for k in ['K','S','W','signed','route']:
        pred+='\n'+show([fields[k]+'仅换物 R%']+[fmt(l['paired'][k]['early14'],100,1)for c,p,l,*_ in z])
    return [t.replace('\n |','\n|').lstrip() for t in [b,rescue,origin,pred]]
if __name__=='__main__':
    for x in tables():print(x+'\n')
