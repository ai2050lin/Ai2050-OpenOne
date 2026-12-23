"""Render local evidence summaries. No access to the client or external services."""
from p4578_stats import *
def pc(v):return f'{v*100:.2f}%'
def bounds(x):return f'{pc(x[0])} [{100*x[1]:.2f}, {100*x[2]:.2f}]'
def write(name,lines):
    (ROOT78/name).write_text('\n'.join(lines)+'\n',encoding='utf-8')
frames=['长','短']
colors='黑蓝棕灰绿橙粉紫红白黄'
def render():
    plots=[];evidence=['# P4578 · 干预结果与对照','',
      '每格为 11 色去均值分数的误差下降率 G 或配对差，方括号为按科重抽的逐项区间，单位均为百分数。反向替换以受损响应为目标。解除遮断以全遮断到正常为分母，其他条件以受损到正常为分母。预测表另以对应联合分差的平方和为分母。','']
    tests=['# 冻结判据逐组检查','','G 的配对差以百分点列出。加法及二阶项给出预测 R 和相对最优单项或双项的增益。区间下界须大于零，预测 R 点估计另须达到 80%。','']
    cases=['# ARPA11 · Aristida patula','','每次都用学名，前文强调花，面板花色为绿。数字为 11 色中三个候选的原始组分数，首选在全部 11 色中确定。','']
    who=next(i for i,x in enumerate(plants) if x['id']=='ARPA11')*4
    for f,lab in enumerate(frames):
        res=jsonread(OUT78/f'effects{f}.json')
        allgroup=res['groups']['all'];m=allgroup['metrics']
        raw=oriented(get(f));example=raw[who]
        rows=[]
        cases+=[f'### {lab}模板','','| 条件 | 绿 | 红 | 白 | 首选 |','|---|---:|---:|---:|---|']
        for j in [0,2,4,1,3]:
            key=names[j]
            tags=nwr if j in (1,3) else abc
            points=[]
            for idx in [0,1,2,4,3,5,6,7]:
                score=example[j,idx];top=colors[score.argmax()]
                points.append([tags[idx] if idx else '基线',*m[key+'.'+tags[idx]],top])
                cases.append(f'| {key} {tags[idx]} | {score[4]:.4f} | {score[8]:.4f} | {score[9]:.4f} | {top} |')
            if j in (0,2):
                points.insert(1,['只换状态',*m[key+'.inherit'],colors[example[2-j,7].argmax()]])
            rows.append(points)
        plots.append(rows)
        cases+=['']
        evidence+=[f'### {lab}模板 · 后段更换、直接遮断与解除遮断','','| 项目 | 受损起点换入正常 | 正常起点换入受损 | 全遮断后开放 |','|---|---:|---:|---:|']
        for key in abc[1:]+['inherit','vsState','dropA','dropB','dropC','off']:
            evidence.append('| '+key+' | '+' | '.join(bounds(m[j+'.'+key]) if j+'.'+key in m else '—' for j in ['late','reverse','unmask'])+' |')
        evidence+=['','inherit 只换七处状态，vsState 为重读三段相对只换状态，drop 为全段与去掉指定段的配对差。off 为当前起点下全部遮断。','',
         '| 条件 | 首选与正常相同 | 首选命中面板 | 相比正常答对转错 | 相比正常答错转对 |','|---|---:|---:|---:|---:|']
        top=raw.argmax(-1);truth=gold.repeat(4);clean=top[:,2,0];hit=clean==truth
        for j in (0,4,1):
            for k in [0,1,2,4,3,7]:
                u=top[:,j,k];ok=u==truth
                evidence.append(f'| {names[j]} {(nwr if j==1 else abc)[k]} | {(u==clean).sum()} | {ok.sum()} | {(hit&~ok).sum()} | {(~hit&ok).sum()} |')
        evidence+=['',f'### {lab}模板 · B13 状态和最终分数','','| 干预 | hs[14] | hs[20] | hs[26] | hs[32] | 末块残差 | 11 色 |','|---|---:|---:|---:|---:|---:|---:|']
        for j in ['B13','B13rev']:
            for k,tag in enumerate(nwr[1:]+['B12'],1):
                evidence.append('| '+j+' '+tag+' | '+' | '.join(pc(res['states'][str(l)][j]['g'][k])for l in (14,20,26,32,40))+' | '+bounds(m[j+'.'+tag])+' |')
        evidence+=['','### 16 种状态和来源组合的方差分解','','| 正交项 | 方差占比 |','|---|---:|']
        for key in ['S','A','B','C','AB','AS','BS','joint','anyS','anyB']:
            evidence.append('| '+key+' | '+bounds(m['W.'+key])+' |')
        evidence+=['','joint 已包含 AB、AS、BS 等所有交互。anyS 与 anyB 各自合计包含该因子的所有项，两列有重叠。','']
        for sub in ['old','new','all']:
            mt=res['groups'][sub]['metrics']
            tests+=[f'### {lab}模板 · {sub}','','| 方向 | 重读减继承 | 去 A 损失 | 去 B 损失 | 去 C 损失 |','|---|---:|---:|---:|---:|']
            def line(j,cols):return '| '+j+' | '+' | '.join(bounds(mt[j+'.'+k])for k in cols)+' |'
            for j in ['late','reverse']:tests.append(line(j,['vsState','dropA','dropB','dropC']))
            tests+=['','| 方向 | 全部减 B12 | 换行减 flower | 换行减其余五处 |','|---|---:|---:|---:|']
            for j in ['B13','B13rev']:tests.append(line(j,['vsB12','N-W','N-R']))
            tests+=['','| 方向 | 加法 | 胜单项 | 二阶 | 胜双项 |','|---|---:|---:|---:|---:|']
            for j in names:tests.append(line(j,['model.sum','model.sum.adv','model.pair','model.pair.adv']))
            tests+=['']
    html=Path(__file__).with_name('p4578_plot.html').read_text(encoding='utf8')
    write('name-reading.html',[html.replace('__DATA78__',json.dumps(plots,ensure_ascii=False))])
    write('effects.md',evidence);write('checks.md',tests);write('example.md',cases)

    ahead=jsonread(OUT78/'ahead.json')
    forecasts=['# 从词嵌入和 hs[8] 提前预测干预响应','','训练 142 种，预测 438 种。区间按科重抽，训练集固定。每列为相对预测零变化的平方误差下降率。负数表示更差。paired、pairAdd、pairProd 额外读取 B0–7 受损路线的 hs[8]。','']
    for src in [0,1]:
        z=jsonread(OUT78/f'bridge{src}.json')
        for dst in [0,1]:
            k=f'{src}{dst}'
            tab=z['results'][str(dst)]
            forecasts+=[f'### {frames[src]} → {frames[dst]}','','| 输入 | 七处状态 | 属内 | 焦点差 | ABC 分差 | B13 分差 |','|---|---:|---:|---:|---:|---:|']
            for key,y in tab.items():
                forecasts.append('| '+key+' | '+' | '.join(bounds(a)for a in y[0]+[y[8][0],y[9][0]])+' |')
            forecasts+=['','| 输入 | 换行 | Typ | ical | flower | color | 冒号 | 引号 |','|---|---:|---:|---:|---:|---:|---:|---:|']
            for key in ['embedding','pred8','name8','add8','prod8','paired','pairProd']:
                forecasts.append('| '+key+' | '+' | '.join(pc(row[0][0])for row in tab[key][1:8])+' |')
            forecasts+=['','| 实测单项拟合 | 三个系数 | 等权 | 学习系数 | 提前预测单项再加 | 提前预测单项加权 | 直接提前预测联合 |','|---|---|---:|---:|---:|---:|---:|']
            for key,t in ahead['mix'][k].items():
                forecasts.append('| '+key+' | '+', '.join(f'{x:.3f}'for x in t['weights'])+' | '+' | '.join(pc(x[0])for x in t['gain'])+' |')
            forecasts+=['','| 输入 | A | B | C | ABC | ABC 属内 | ABC 焦点差 |','|---|---:|---:|---:|---:|---:|---:|']
            for key in ahead['model']:
                u=ahead['results'][k]
                forecasts.append('| '+key+' | '+' | '.join(pc(r[0])for r in u['total'][key]['gain'][:4]+[u[q][key]['gain'][3]for q in ['within','focus']])+' |')
            forecasts+=['']
    write('forecast.md',forecasts)
if __name__=='__main__':render()
