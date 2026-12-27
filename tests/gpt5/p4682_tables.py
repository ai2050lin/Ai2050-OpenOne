"""Publish full comparison tables and a row-level cross-model index, without pooling models."""
from p4682_panel import *
def ci(a):
    if a is None:return '—'
    return '%.3f [%.3f, %.3f]'%tuple(a)
def table(tag):
    main=read(B/f'{tag}_summary.json')
    atlas=read(B/f'{tag}_atlas.json')
    late=read(B/f'{tag}_late.json')
    lines=[f'# P4682 · {tag}', '### 早期替换及其后果',
      '同一批 32 对异色材料、512 问。原问答对 %d 行。两种分配均对 %d 行，涉及 %d 对。192 条同色对照原问正确 %d 行。区间按材料对重抽。'%(main['correct'],main['strong'],main['groups'],main['same']),
      '|分支|目标色领先量|目标胜出|双对中胜出|第三色阻挡|原正确同色损伤|','|---|---|---:|---:|---:|---:|']
    for k,r in main['scores'].items():
        lines.append(f"|{k}|{ci(r['margin'])}|{r['success']}|{r['strong']}|{r['blocked']}|{r['harm']}|")
    lines+=['','每个分支比较目标色对其余十色的领先量。order、text、tail、joint 系列改问部位，其余主要分支交换材料。两种操作同目标，不能视为同一种处理。reverse 是仅换序的重放对照，原答案应保持。zero、retain 等自然消融看下面的全词表结果，不能把错到另一种颜色当作恢复。','',
            '|对比|全异色逐项 95%|双对逐项 95%|校正区间（仅前三项为主检验）|','|---|---|---|---|']
    for k,r in main['tests'].items():
        a,b=r['diff']
        lines.append('|%s|%s|%s|[%.3f, %.3f]|'%(k,ci(a),ci(b),*r['adjusted']))
    lines+=['','### 后续材料重读与联合切断','',
        '|分支|目标色领先量|胜率|目标胜出|双对中胜出|第三色阻挡|原正确同色损伤|','|---|---|---|---:|---:|---:|---:|']
    for k,r in late['branches'].items():
        lines.append(f"|{k}|{ci(r['m'])}|{ci(r['rate'])}|{r['n']}|{r['correct']}|{r['blocked']}|{r['harm']}|")
    lines+=['','|对比|逐项 95%|校正区间（仅前四项为补充检验）|','|---|---|---|']
    for k,r in late['tests'].items():
        lines.append('|%s|%s|[%.3f, %.3f]|'%(k,ci(r['estimate']),*r['adjusted']))
    lines+=['','### 自然问题的全词表 KL','',
        '|分支|KL 或比值|','|---|---|']
    lines+=[f'|{k}|{ci(v)}|' for k,v in main['kl'].items()]
    lines+=['','KL 为原问相对于干预分布的散度，越小越接近原问。fraction 是只保留候选的平均 KL 除以全部置零的平均 KL。specific 为移除候选减去移除活跃群。','',
       '### 提前预测','',
       '|输入|边界 MAE|最高第三色|赢家|切断损失 MAE|方向|阻挡命中 / 报警|','|---|---|---|---|---|---|---|']
    for k,r in main['prediction'].items():
        lines.append('|'+k+'|'+'|'.join(ci(r[u]) for u in ['mae','third','top','effect','sign'])+f"|{r['tp']}/{r['alert']}|")
    lines+=['','### 各层自然末位的分配差异','',
      '依次为均方根和四项能量分数。assignment 表示两种材料在哪个部位，role 表示问题所问部位，order 表示先说哪一部分。hs0 无差异，比例未定义。','',
      '|hs|RMS|assignment|× order|× role|× order × role|桥接末位对自然换料差的误差降低率|','|---|---:|---:|---:|---:|---:|---|']
    for k,r in enumerate(atlas['different']['layers']):
        values='|'.join('%.4f'%v for v in r['fraction']) if r['fraction'] else '—|—|—|—'
        lines.append('|%d|%.4f|%s|%s|'%(k,r['rms'],values,ci(atlas['bridge'][str(k)]['reconstruction']) if k>=9 else '—'))
    lines+=['','### 可复核入口','',
         '按 row 和 family 对齐 *_cases.csv、*_late.csv、*_test.json。*_units.csv 记录原生零起层号、单元、匹配索引及响应，*_atlas.json 保存首行、成功与失败样本及分解。原始分支详见 README.md。']
    (B/f'{tag}_tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def index():
    data=[]
    for tag in models:
        with open(B/f'{tag}_cases.csv',encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
        with open(B/f'{tag}_late.csv',encoding='utf-8-sig') as f:u=list(csv.DictReader(f))
        assert len(r)==len(u)==704
        assert all(i['prompt']==j['text'] and int(i['row'])==int(j['i']) for i,j in zip(r,u))
        data.append((r,u))
    out=[]
    for n in range(704):
        row=dict(row=n,group=n//16,frame=(n//8)%2,assignment=(n//4)%2,order=n//2%2,role=n%2,donor=n^4,prompt=data[0][0][n]['prompt'])
        for tag,(r,u) in zip(models,data):
            assert row['prompt']==r[n]['prompt']
            for k in ['base','bridge','predMargin','cut','keep','pairOK']:row[tag+'_'+k]=r[n][k]
            for k in ['late','both','cut','keep','ctrl','ctrlkeep']:row[tag+'_supp_'+k]=u[n][k]
        out.append(row)
    with open(B/'aligned.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
if __name__=='__main__':
    for tag in models:table(tag)
    index()
