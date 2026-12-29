from p4726_score import *
lines=[]
def table(title,head,rows):
    lines.extend(['### '+title,'','|'+head+'|','|'+'---|'*(1+head.count('|'))])
    lines.extend('|'+'|'.join(map(str,row))+'|'for row in rows)
    lines.append('')
def compact(v):return ' / '.join(f'{x:.4f}'for x in v)
def interval(v):return f'{v[0]:+.5f} [{v[1]:+.5f}, {v[2]:+.5f}]'
lines+=['### 读表','主组 within 为 122 对同属，exclude 为排除 P4725 复核组重属后的 112 对，new 为 70 对新属跨属。花色和花季共用 15 词。主组学名 L3 差为三项校正，分支效应为 18 项校正，其他报告作敏感性分析。L0 至 L3 为注入后、随后一至三块后的提前读出。g 正表示垂直能量占优，差为花季减花色。S/C 指花季/花色方向来源，前缀 color、season、all 为计分集合。','']
for t in MODELS:
    d=R/t
    e=read(d/'effects.json');p=read(d/'pred.json');a=read(d/'eligibility.json')['stats'];m=e['within']['latin']['modes'];x=read(d/'axes.json')
    table(t+' 固定同向同幅的干预','条件|花色g|花季g|差及区间|完整减此条件|正差对数',[[k,*[round(i,5)for i in y['g']],interval(y['contrast']),interval(y['fullMinusClamp']),y['positive']]for k,y in m.items()])
    table(t+' 条件迁移','分组|名称|原方向源|改花色源|缓存交换|入口贡献|缓存贡献|个体份额 色原、色垂、季原、季垂',[[group,name,*[interval(r['modes'][i]['contrast'])for i in ['L3','allC3','allKV']],*[interval(i)for i in r['stateCache']],compact(np.array(r['individualShare']).ravel())]for group,w in e.items()for name,r in w.items()])
    table(t+' 联合读出的拆分（探索）','组别及来源|十一色内部|四季内部|色季组间|仅两组内部|逐对等权',[[k,*[interval(i)for i in r['creditCI']],interval(r['withinCI']),interval(r['equalCI'])]for k,r in x['L3'].items()])
    table(t+' 按联合候选集计算的恢复率','组|名称|方向|花色题|花季题',[[group,name,k,*[round(i,5)for i in r]]for group,w in e.items()for name,u in w.items()for k,r in u['rescue'].items()])
    table(t+' 自然花色 55 分差误差','组|名称|预测器|共同 RMSE|个体 RMSE|自然赢家吻合率|基线减 hs14 共同 MSE|基线减 hs14 个体 MSE',[[group,name,k,*[round(i,5)for i in r['rmse']],round(r['win'],4),*([interval(i)for i in r['improvement']]if 'improvement'in r else ['—','—'])]for group,w in p.items()for name,u in w.items()for k,r in u.items()])
    table(t+' 首问学名花季源预测，模型首选而非事实答案','组|方法|增益方向命中/训练多数基线/对数|四季翻转命中/实翻/误报/对新赢家/总|15词同上',[[group,k,[r['hit'],r['baseline'],len(groups[group])],*[[r[l][h]for h in ['tp','actual','fp','new','total']]for l in ['bloom','pooled']]]for group,u in p.items()for k,r in u['latin'].items()])
    table(t+' 真实花色资格','组|对数|每种问法组合总行|学名对|俗名对|仅属对|空名对|双名四答全对株数|其中仅属全错|两株八答全对的对号',[[k,r['pairs'],4*r['pairs'],r['latin'],r['alias'],r['genus'],r['blank'],r['both0']+r['both1'],r['except0']+r['except1'],r['qualified']]for k,r in a.items()])
    table(t+' 同属两方向度量（探索）','名称|进度|g色|g季|各向异性色|各向异性季|强度改变项|主轴转向项',[[k,j,*[round(v,5)for v in r]]for k,w in read(d/'tensor.json')['within'].items()for j,r in enumerate(w['trace'])])
(R/'tables.md').write_text('\n'.join(lines),'utf8')
