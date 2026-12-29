from p4752_panel import *
from p4752_score import ci
import json
def report():
    out=['# P4752 · 统一坐标与逐组因果读数','',
    '![轨迹](paths.png)','![消融](groups.png)','',
    '各模型同一批 32 类各 8 个留出词。类别按发现词首问四属性平均原型比对留出词第二问四属性，随机 3.125%。同词检索在同类 8 个词内，四问属性循环错开后汇总相似度，随机 12.5%。属性读出在各词四问去均值后比较跨措辞属性中心，随机 25%，未控制问题长度。并列按数量均分。提示余弦指两套异词提示的两义差向量之间的余弦，等提示长度 30 词，零向量记 0。各层为独立读出。']
    summary={}
    with (R/'case_results.jsonl').open('wb')as results:
        for k in MODELS:
            path=R/(k+'_cases.jsonl')
            results.write(path.read_bytes())
            g=read(R/(k+'_geometry.json'));m=read(R/(k+'_scores.json'));u=read(R/(k+'_transfer.json'));n=read(R/(k+'_native.json'))
            out+=['',f'## {k}',f'[类别关系]({k}/classes.png) · [路由]({k}/routes.png) · [原生编号]({k}_edges.csv) · [分组]({k}_scores.json)','',
             '|状态|类别%|同词%|匹配类别余弦差|属性%|先词后提示|先提示后词|','|---|---:|---:|---:|---:|---:|---:|']
            for name,a in g['coords'].items():
                if name not in u['stats']:
                    out.append(f'|{name}|{a[0]*100:.2f}|{a[2]*100:.2f}|—|—|—|—|');continue
                b=u['stats'][name]
                out.append(f"|{name}|{a[0]*100:.2f}|{a[2]*100:.2f}|{b['categoryGap'][0]:.4f}|{100*b['attrTransfer']:.2f}|{a[6]:.3f}|{a[9]:.3f}|")
            h=m['hold1'];mat=np.array(h['matrix'])
            cols=['颜色','形状','质地','类别'];out+=['','匹配类别差为等词元数、无重复词元及三字符片段的同类减跨类相似度。mass 与 write 为各头的质量与向量长度，未保留方向。','',
             '|问题 / 删除群，KL × 1000|颜色|形状|质地|类别|多义|活跃|等幅|','|---|---:|---:|---:|---:|---:|---:|---:|']
            for i,r in enumerate(mat):out+=['|'+cols[i]+'|'+'|'.join(f'{x*1000:.4f}'for x in r[1:8])+'|']
            out+=['','|问题|本组减另三组平均|本组减等幅|预设候选|严格胜所有其余属性组及等幅|','|---|---:|---:|---:|---:|']
            strong=[]
            fmt=lambda r:' / '.join('%.4f'%(1000*x)for x in r)
            for j,title in enumerate(['合并']+cols):
                st='—'
                if j:
                    table=np.array(list(m['perClass'].values()))[:,j-1]
                    margins=[ci(table[:,j]-table[:,v])for v in [1,2,3,4,7] if v!=j]
                    st=str(all(p[1]>0 for p in margins));strong.append(st=='True')
                out+=[f"|{title}|{fmt(h['other'][j])}|{fmt(h['equal'][j])}|{h['passed'][j]}|{st}|"]
            out+=['','上表单位千分之一 nat。顺序为均值 / 95%下界 / 上界。最右列为事后逐组比较，未校正多重性。','',
            '|多义顺序|候选正确/64|双义均对/32|两套提示均对/32|消融的分差损失减等幅损失|','|---|---:|---:|---:|---:|']
            for j in (0,1):
                a=m['sense'][str(j)]
                out.append(f"|{['词在前','提示在前'][j]}|{a['correct'][0]}|{a['both'][0]}|{a['bothCues']}|"+' / '.join(f'{v:.4f}'for v in a['vsEqual'])+'|')
            out+=['','|旧材料|题数|候选正确|全词表首词严格命中|','|---|---:|---:|---:|']
            for name,a in m['legacy'].items():out.append('|'+name+'|'+'|'.join(map(str,a))+'|')
            summary[k]=dict(held=h,strictPostHoc=strong,senses=m['sense'],legacy=m['legacy'],units=n,overlap=m['overlap'])
            print(k,'strict',strong)
    write(R/'conclusion.json',summary)
    (R/'tables.md').write_text('\n'.join(out)+'\n','utf8')
if __name__=='__main__':report()
