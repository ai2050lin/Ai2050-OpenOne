"""Tables with denominators and controls for the local desk record."""
from p4722_score import *
def fmt(x):return f'{100*x:.2f}'
def ci_text(a):return f'{fmt(a[0])} [{fmt(a[1])}, {fmt(a[2])}]'
def generate():
    def tab(cols):
        lines.extend(['','| '+' | '.join(cols)+' |','|'+'---|'*len(cols)])
    def row(*args):lines.append('| '+' | '.join(map(str,args))+' |')
    q=['花色','叶色','叶序','花季']
    tgs=list(MODELS)
    readf=lambda t,f:read(R/t/(f+'.json'))
    sm=[readf(t,'summary')for t in tgs]
    deep=[str(round(describe(t)['blocks']*.85))for t in tgs]
    lines=['### 资料覆盖与行为','每条植物有四题。按长问法、学名计，组色在十一候选中按集合，浅色奶白用白代理。仅属与 Unknown 是重复输入按对应物种真值评分。同属异值双对要求同一对的两个答案都正确。双名双问要求八次全对。']
    tab(['模型','问题','学名','仅属','Unknown','异值双对','两问均双对','双名双问异值','双名双问同值'])
    for t,m in zip(tgs,sm):
        for b,x in enumerate(m['behavior']):
            ratio=lambda a,b:f'{a}/{b}'if b else '缺测'
            row(t,q[b],*[ratio(y,x['known']) for y in x['full']],ratio(x['distinct_both'],x['distinct']),ratio(x['distinct_stable'],x['distinct']),ratio(x['dual_stable'],x['dual_distinct']),ratio(x['dual_same_stable'],x['dual_same']))
    lines+=['','### 干预与因果对照','主分数取 12 个异属性格的等权均值，单位为恢复百分比。对照列为正序减对照的百分点差。每列附属级重抽区间。中段探索，后段四列下界都正才过门。']
    tab(['模型','层','正序','正序减反序','减随机','减打乱','原量等长','非等长'])
    for t,m in zip(tgs,sm):
        for k in list(m)[1:]:
            r=readf(t,'independent')[k]['profile']
            row(t,k,*map(ci_text,m[k]['gate']),*[fmt(r[i]['cross'][1]) for i in ('same_len','diff_len')])
    lines+=['','### 可读性、功能与预报分开','各模型后段，括号为探索性 95% 区间。按多属性终端状态计算真配对有符号差向量余弦。别名优势为交换两个别名后的误差减去正确方向的误差，单位为各模型自己的平方分数，不能跨模型直接比较。仅保留学名与两别名词片集合无交集的同花色对。']
    tab(['模型','无重叠对数','同物对余弦','别名优势','跨名预报减误 正/反 %','hs14消融减误 %'])
    for t,k in zip(tgs,deep):
        r=readf(t,'alias');u=r['states'][k];a=readf(t,'analysis')['predict']
        txt=lambda v:'%.4f [%.4f,%.4f]'%tuple(v)
        row(t,r['n'],txt(u['cosine']),txt(r['alias_mse_advantage']),fmt(u['forward'][0])+' / '+fmt(u['reverse'][0]),ci_text([a['estimate'],*a['interval']]))
    lines+=['','### 额外剂量实测','原留出已暴露，使用开发组短问估算剂量。均为 12 格平均。最后两列的区间按留出属重抽，区间未做多重校正。']
    tab(['模型','全量 %','半量 %','开发剂量 %','减半量百分点','减随机百分点'])
    for t in tgs:
        r=read(R/'gain'/t/'result.json')
        row(t,fmt(r['mean'][1]),fmt(r['mean'][2]),ci_text(r['paired']['zero']),ci_text(r['paired']['half']),ci_text(r['paired']['random']))
    lines+=['','### 千里光属原始读数','第 1 对（零起），长问法，A 为 Senecio triangularis，B 为 Senecio hydrophiloides。以花色群干预花季的两株夏减春分差之差。下表原始顺序为 A春、A夏、B春、B夏。']
    tab(['模型','层','原始四项','自然','去差','正序','反序','开发剂量'])
    for t,k in zip(tgs,deep):
        r=readf(t,'independent')[k]
        vals=np.array(r['example'][0])[:,:2].ravel()
        g=read(R/'gain'/t/'result.json')
        row(t,k,', '.join('%.5f'%x for x in vals),*['%.5f'%x for x in [*r['season_margin'][:4],g['senecio'][3]]])
    (R/'tables.md').write_text('\n'.join(lines)+'\n','utf8')
if __name__=='__main__':generate()
