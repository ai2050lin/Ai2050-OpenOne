"""Render frozen contrasts with source IDs and examples of opposing effects."""
from p4764_atlas import *
from p4764_lookup import lookup
import csv
indicator={'qwen':'upGain','glm':'entropy','llama':'literalCtrl'}
names={'qwen':'Qwen3-14B · B34 三单元','glm':'GLM-4-9B · B33–39 固定群','llama':'Llama-3.1-8B · B30–31 固定群'}
detail={'qwen':'补 Up 相对联合阻断的原首选 log p 增量。正值代表挽回，仍须比较上游对照、匹配群和只补 Gate。','llama':'关目标群相对关匹配群的输入词字面首片 log p 增量。Define 不以复读为正确。','glm':'关群减原样的全词表熵。负值代表更集中，须另查原文首片。'}
def render(t,r,obj,writer,extra=False):
    k=t.k;metric=indicator[k];p=primary[k];group=obj['parent']['group']
    rows=['## '+{'extension':'对称短句补测','qualified':'两侧答对补测',False:'主面板'}[extra],'',obj['run']+'。'+detail[k],
          '末位生成第 0 步。下表为同一对照中两侧的均值和甲减乙，单位 nat，方括号为重采样 95% 区间。星号表示不足 50 对，只作诊断。','',
          '|对照|对数|平均概率绝对差|甲|乙|甲减乙|','|---|---:|---:|---:|---:|---:|']
    for label,uv in t.validPairs.items():
        report=r['pairs'][label];a,b=uv.T
        if not len(a):
            rows.append('|'+titles[label]+'|0*|—|—|—|—|');continue
        def value(v):return ci(v[metric])if metric in v else '无对应端点'
        row=[titles[label],str(len(a))+(''if report['eligible']else '*'),f"{report['avgGap']:.4f}",value(report['first']['ci']),value(report['second']['ci']),value(report['difference'])]
        rows.append('|'+'|'.join(row)+'|')
        for i,j in uv:
            vals=t.measures[metric];pos=len(t.doc['seq'][i])-1
            writer.writerow([k,extra or 'main',label,int(report['eligible']),t.ids[i],i,j,t.rows[i]['text'],t.rows[j]['text'],t.ref[i],t.ref[j],pos,t.doc['seq'][i][-1],t.orig[i],t.token(t.orig[i]),t.p[i],t.p[j],abs(t.p[i]-t.p[j]),metric,vals[i],vals[j]])
    rows+=['','### 全量与选择偏差检查','','|条件|样本|首选平均概率|关群后首选改变|主读数|','|---|---:|---:|---:|---:|']
    for a,name in ({'object':'问物','label':'问标签'}if extra else labels).items():
        b=r['full'][a]
        if b['n']:rows.append(f"|{name}|{b['n']}|{b['meanP']:.4f}|{b['arms']['off']['flips']}|{value(b['ci'])}|")
    primary_result=r['pairs'][p]
    if primary_result['n']:
        m=primary_result
        rows+=['','### 作用范围与反例','',f"主对照 {m['n']} 对，平均概率差 {m['avgGap']:.5f}，最大 {m['maxGap']:.5f}。"]
        if k=='qwen':
            rows+=['','|条件|原命中|关上游后命中|补 Up 后命中|补 Up 相对补 Gate|上游损伤减对照|六项区间同过|','|---|---:|---:|---:|---:|---:|---|']
            for i,b in enumerate(('first','second')):
                x=m[b];f=x['arms'];w=x['ci']
                rows.append(f"|{['物体','标签'][i]}|{f['clean']['hits']}|{f['both']['hits']}|{f['up']['hits']}|{ci(w['upVsGate'])}|{ci(w['damageVsControl'])}|{'是' if x['upPass'] else '否'}|")
            if not m['eligible']:rows+=['','样本不足，区间不能作为通过判据。']
            if extra=='qualified':rows+=['','行 9 关上游使 yellow 变为 different，补 Up 后回到 yellow。配对中问标签 3 次受损只救回 1 次。']
            if extra=='extension':rows+=['','全部原首选为错误的 red，只作失败反例。行 1113 补 Up 将 white 改回 red，粉色答案的概率下降。']
        elif k=='llama':
            rows+=['','相对匹配群的甲乙差 '+ci(m['difference']['literalCtrl'])+'。相对原样为 '+ci(m['difference']['literalGain'])+'。97 对首选冒号，20 对首选 a。语境与首选高度混杂，抄写在不同句尾可反向变化。']
        else:
            rows+=['','原文首片 log p 增量 '+ci(m['mean']['refGain'])+'。324 句中 305 句熵下降，命中保持 174。集中度变化不能代替正确性。']
    u,v=t.validPairs[p].T
    if len(u):
        score=t.measures[metric]
        vals=score[u] if t.q else (score[u]+score[v])/2 if k=='glm' else score[u]-score[v]
        rows+=['','### 固定对照中的两端样本','','按主读数选出的事后极值，供复核，不能代替全组估计。']
        for h in [np.argmin(vals),np.argmax(vals)]:
            for i in [u[h],v[h]]:
                rows+=['',f"行 {i} · {t.rows[i]['text']}",f"原首选 {t.orig[i]} {t.token(t.orig[i])!r}，概率 {t.p[i]:.5f}，关群后 {t.token(t.win[i,2])!r}，用于主读数的首选序列 {[(a,t.token(t.win[i,t.ix(a)])) for a in (['both','up'] if k=='qwen' else ['off','ctrl'])]}，{metric} {score[i]:+.5f}。"]
        access=lookup(k,t.names[0],int(u[0]),comparison=extra or None)
        assert access['pair']==[u[0],v[0]] and len(access['examples'])==2
    return rows
def run():
    check_write(R,128<<20)
    with (R/'pairs.csv').open('w',encoding='utf-8-sig',newline='')as o:
        writer=csv.writer(o)
        writer.writerow('model panel comparison eligible family rowA rowB promptA promptB refA refB lastPosition lastToken topID topToken pA pB absGap metric valueA valueB'.split())
        for k in MODELS:
            t,r,obj=publish(k)
            gid=obj['parent']['group'];members=obj['groups'][gid]['ids']
            text=['# '+names[k],'',gid+' · '+'、'.join(members),'','[原生索引和逐条件读数]('+k+'.json) · [上一版](../p4763/'+k+'.md) · [完整配对表](../../../../tests/gpt5/result/p4764/pairs.csv) · [判定与边界](../../../../tests/gpt5/result/p4764/README.md)','']
            text+=render(t,r,obj,writer)
            if k=='qwen':
                for tag in ['extension','qualified']:text+=['']+render(*publish(k,tag),writer,tag)
            (release/f'{k}.md').write_text('\n'.join(text)+'\n','utf8')
            print(k,len(members))
if __name__=='__main__':run()
