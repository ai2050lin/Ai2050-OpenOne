from p4786_stats import *
import csv
def f(a):return '—' if a is None else f'{a:+.4f}'
def make():
    lines=['# P4786 · 物体属性的跨层原生图谱','',
    '[研究报告](../../../..//tests/gpt5/result/p4786/README.md) · [条件和指标](../../../../tests/gpt5/result/p4786/protocol.md) · [逐题输入](../../../../tests/gpt5/result/p4786/rows.json)','',
    '每次只输入一个物名和一个属性。图谱区分自然前向中看得到的信息、撤掉一组后实际改变的首词、上游写入受损后群回填的作用。编号从零开始。JSON 保留全名单、层状态、对照、运行哈希，CSV 提供按层、头、单元、属性查询的原生坐标。按行为合格的新物体第二问统计，几何读出另计。','',
    '## 对照材料','',
    '类别中心由第一问发现集确定。类内先求平均，再减发现集总体均值，测第二问物体与各类中心的余弦，取最近类。两种位置分别测。新增类别题中剔除没有对应发现中心的两类，留下 129 个物体。分母不按行为筛。类别词取工作表，26 个候选类，未给模型看。hs[0] 末位同词无区分力，忽略并列结果。','',
    '跨属性比较把第二问颜色或用途与第一问类别配对，限同类、名字分词数相同、至少两名可比者。每侧先减该侧样本均值，按余弦找同物。机会率按每题候选数的倒数平均。此处同物使用原名，允许词形识别。行为不作门槛，组均值只作描述。','']
    for tag in MODELS:
        g=read(atlas/(tag+'.json'));st=read(R/tag/'stats.json');block=g['block']
        add=lines.append
        lines.extend([f'## {tag} · B{block}','','[名单与跨层读数]('+tag+'.json) · [全层末位到物名]('+tag+'_heads.csv) · [单元与上下游]('+tag+'_units.csv) · [原始得分](../../../../tests/gpt5/result/p4786/'+tag+'/output.npz) · [逐题结果](../../../../tests/gpt5/result/p4786/'+tag+'/cases.jsonl)','',
          '|hs|物名类别命中 /129|末位类别命中 /129|从颜色找回同名|从用途找回同名|','|---|---:|---:|---:|---:|'])
        for r in g['layers']+[dict(layer='units')]:
            j=r['layer'];pair=g['cross'].get(str(j),[])
            vals=[f"{e['win']:.1%} / {e['n']} 名" for e in pair]or['—','—']
            add('|'+str(j)+'|'+str(r['name']['correct']if j!='units'else '—')+'|'+str(r['last']['correct']if j not in (0,'units')else '—')+'|'+'|'.join(vals)+'|')
        add('')
        add('units 行只用共有候选的 24 项乘积激活。颜色和用途的同类等长机会率分别为 '+ '、'.join(f"{r['chance']:.1%}" for r in g['cross']['units'])+'。')
        add('')
        for k,ids in zip(names+['共有候选'],g['groups']):add(f"- **{k}群**　"+'、'.join(map(str,ids)))
        add('')
        add('前三群两两交集（色类、色用、类用）为 '+str(g['overlap'])+'。共有候选优先选出后从各群排除，不可据重叠数估算参数复用率。单元号只标出候选资格，未逐一消融。')
        add('')
        lines.extend(['### 对同一批题撤不同群','','|问题|合格|撤颜色群|撤类别群|撤用途群|撤共有群|撤匹配群|等幅对照|','|---|---:|---:|---:|---:|---:|---:|---:|'])
        for r in st['summary'][:3]:
            add(f"|{names[r['task']]}|{r['qualified']}|"+'|'.join(map(f,r['damage'][1:4]+[r['shared']]+r['damage'][4:6]))+'|')
        add('')
        add('表中为原自然赢家的对数概率下降量，单位 nat，负值表示受益。共有群没有专属等幅臂。仅看同时合格的同物异属性，撤本群减撤对方群损伤、两方向取均值如下。')
        add('')
        for k,v in st['matched'].items():add(f"- {names[int(k[0])]}与{names[int(k[1])]}　{v['n']} 个，{f(v['ownMinusOther'])} nat")
        add('')
        lines.extend(['### 末位物名写入与群回填','','|属性|本层读名 V 范数最高头|该头读名概率|去读名损伤|目标回填增益|匹配回填增益|回填净胜|首词失守|目标救回|匹配救回|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        heads=list(csv.DictReader((atlas/(tag+'_heads.csv')).open(encoding='utf-8-sig')))
        for r in st['summary'][:3]:
            a=names[r['task']]
            h=max([v for v in heads if int(v['block'])==block and v['attribute']==a],key=lambda v:float(v['nameVNorm']))
            add(f"|{a}|H{h['head']}|{float(h['mass']):.3f}|{f(r['route'])}|{f(r['med'])}|{f(r['medPeer'])}|{f(r['med']-r['medPeer'])}|{r['blocked']}|{r['medHit']}|{r['peerHit']}|")
        add('')
        add('最高头是观察排序，去读名同时作用于该层全部头的末位物名 V 贡献，不重新归一。去读名对其他层没有阻断。回填增益与受损态比。零损伤事件不能当作救援成功。')
        add('')
        lines.extend(['### 换问与跨物供体','','|属性|同值异物合格|其中异类|换问优势|异值异物合格|其中同类|换问优势|双名和同值错物交集|真名优势|','|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for r in st['summary'][:3]:
            a=r['sameTest'];d=r['differentTest'];n,adv=r['aliasVsSame']
            add(f"|{names[r['task']]}|{a['n']}|{a['n']-a['sameClass']}|{f(a['adv'])}|{d['n']}|{d['sameClass']}|{f(d['adv'])}|{n}|{f(adv)}|")
        add('')
        add('同值与异值按人工参考集合完全相同和无交集选取，供体答案也要求双问命中，实际首选词可能不同。换问优势指同物另一问回填的 L 减去对应错物回填的 L。真名优势为别名回填减同值错物回填。资料只够逐例检查。')
        add('')
    lines.extend(['## 文件口径','','单位 CSV 的 clean 和 cut 来自末位自然输入与去名输入。表内 g 为激活后的门，v 为 Up，Δz = Δg·平均v + 平均g·Δv 精确分成两项，分别报告均值和平均绝对值。两项是恒等分账，无分支单独干预。maxAbsRow/minAbsRow 可去原表查强例和弱例。头 CSV 中 signedDot 为本头物名部分与整体向量在 O 投影前的点积。三模型同编号不可视作同一功能。',''])
    (atlas/'README.md').write_text('\n'.join(lines).replace('../..//','../../'),'utf8')
if __name__=='__main__':make()
