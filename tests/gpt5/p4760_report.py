"""Numeric tables, evidence boundaries and examples. Run after free review."""
from p4760_score import *
def v(a):return '—' if a is None else f'{a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]'
def tab(name,cols,lines):
    return ['### '+name,'',' | '.join(cols.split()),' | '.join(['---']*len(cols.split())),*[' | '.join(map(str,row))for row in lines],'']
def main():
    r=read(R/'review.json');out={}
    doc=['# P4760 · 词位写入与后续读取','','主样本为 48 个新词的 B 表达，每词两义。区间按词族配对重采 4000 次，未作多重检验校正。m 为目标释义与另一释义的完整对数概率差，含句号。所有探查限定于本地三模型与本批英语场景。','','[操作及限制](README.md) · [逐词与反例](families.md) · [层间状态](layers.png) · [结果图](paths.png)','']
    family=['# 逐词观察 · 候选损伤与自由续写','','按材料原序。S 支持，W 明确另一义，G 通用引导，U 未决或混合，O 其余。五字母依次是原样、换词位、禁读、联合、干净 KV 回填。四正为 A/B 四项候选均正，强资格为四项自由生成均支持。正损失表示换词位降低原义分差。','']
    for k in MODELS:
        o=read(R/f'{k}_scores.json');e=read(R/f'{k}_extra.json');a=o['full'];b=r[k]
        out[k]=dict(**o,extra=e,review=b)
        doc+=['## '+k,'',f"完整候选四正 {o['fourPositive']['n']//2}/48 词，生成强资格 {len(b['strong'])}/48 词，交集 {b['both']}/48。按全样本预设方向判定 {o['gates']}。强资格结果另见下表。",'']
        doc+=tab('两义位移在改写前后的余弦','hs 目标词 work 目标词减work 减work胜错组 末位减work',
            [[j,*[v(z[n][stat])if z[n]else '—'for n,stat in [('word_raw','same'),('word_work','same'),('word_specific','same'),('word_specific','gain'),('end_specific','same')]]]for j,z in o['geometry'].items()])
        doc+=['取每词的义一减义二，A、B 分别计算，保留全部原生坐标。错组将 B 顺序轮换一个词。原始词位净相似度还可来自目标词面。work 只是一项固定控制，不能穷尽词形效应。','']
        doc+=tab('B 完整释义分差','臂 均值 原义领先/96 原领先跌出 换词后失位再领先 换词后仍领先再失位',[[n,v(t['m']),t['win'],t['lost'],t['restored'],t['harmed']]for n,t in a['arms'].items()])
        doc+=['00=clean，10=swap，01=block，11=joint。D开=00−10，D禁=01−11，C=D禁−D开。回填=cleanKV−10，早期单损=00−cleanKV，晚期单损=00−swapKV。只换一处 K/V 来源时，其他位置仍自由响应。分摊取两种顺序平均，和严格等于 D开。','']
        names=['open','blocked','comp','blockLoss','jointLoss','repairKV','vsBlocked','repairAcross','repairSpecific','vsRandom','vsWrongWord','vsEnd','earlyOnly','lateOnly','earlyAvg','lateAvg','paired']
        doc+=tab('按材料及长度分层','指标 B A 四正B 强资格B 去句号B 按片均分B 等长B',[[n,*[v(w['ci'][n])for w in [a,o['alternate'],o['fourPositive'],b['strongMeasures'],o['body'],o['length'],e['equal']]]]for n in names])
        doc+=['repairAcross 为采用 A 的另一场景反向位移修复 B，repairSpecific 为该方向相对 work 的优势。vsRandom、vsWrongWord、vsEnd 为随机、换 work、只换末位各自的分差减 swap。等长子集、以下首个分歧词元及逐词符号数为事后诊断。',f"等长 {e['equal']['n']}/96 题，原候选首片重合 {e['sharedFirst']}/96。D开 为正的词 {e['positiveDamage']}/48，修复胜 work 的词 {e['positiveRepair']}/48。",'']
        back=e['direction']['remaining']
        doc+=[f"事后距离检查。修复后相对原状态的距离除以最初损伤距离，跨表达为 {v(back['same'])}，work 为 {v(back['work'])}。同词修复离原状态更近的有 {back['closer']}/48 词。修复后仍比初始损伤更远的 {back['fartherThanDamage']} 词，平均分差修复 {v(e['far']['ci']['repairAcross'])}。该切分只描述几何与功能的差别，不能等同半径配平随机试验。",'']
        doc+=tab('分差损伤落在哪一部分','部分 D开 D禁 C 回填增量',[[name,*[v(e[n]['ci'][b1])for b1 in ['open','blocked','comp','repairKV']]]for n,name in [('onset','首个候选分歧片'),('suffix','分歧后至句号前'),('period','句号')]])
        doc+=['按词元加法分账，后半段使用给定候选前文，与自然生成相区分。','']
        doc+=tab('自由生成与强资格','臂 全B支持 全B串义 全B引导 全B未决 全B其他 原支持转错义 强资格转错义',[[n,*[b['all']['counts'][n].get(t,0)for t in 'SWGUO'],b['all']['fromS'][n].get('W',0),b['strict']['fromS'][n].get('W',0)]for n in A[:5]])
        for n in ('swap','joint'):
            u=b['strict'][n]
            doc+=[f"强资格 {n} 受损 {u['n']} 题、{u['families']} 族，装回干净 KV 救回 {u['restored']}，新增 {u['added']}。是否达到预设真实修复标准 {u['passed']}。",'']
        doc+=tab('逐层偏移','hs 换词后目标RMS 末位换 末位禁 末位联合 末位回填 K头均范数 V头均范数',[[j,*[round(t,5)for t in (z['word'],*z['end'][1:5],*(z['kv']or []))],*(['—','—']if not z['kv']else [])]for j,z in o['trace'].items()])
        doc+=['偏移相对原样，KV 为当前块目标位置受损减原样的逐 KV 头范数均值，不能单独表示功能因果贡献。','']
        family+=['## '+k,'']
        family+=tab('按目标词观察','目标词 A与B场景 四正 强资格 交互余弦 D开 D禁 C KV回填 跨表达修复 胜work 义一 义二',[[x['word'],' / '.join(x['topics']),x['both'],j in b['strong'],*[round(x[n],3)for n in ('specificCos','loss','blocked','C','kv','across','adv')],*b['chart'][j*4+2:j*4+4]]for j,x in enumerate(e['family'])])
        events=[]
        for i in test:
            lab=b['chart'][i]
            if lab[0]=='S'and 'W'in lab[1:4]:
                row=rows()[i];s=read(R/'lookup.json')
                events.append([int(i),row['word'],row['scene'],lab,i//4 in b['strong']])
        if events:family+=tab('出现明确串义的干预样本','ID 词 场景 臂标签 强资格',events)
    write(R/'conclusion.json',dict(phase=4760,models=out,audit=read(R/'audit.json'),scope='offline exploratory natural English and teacher-forced paired meanings'))
    for name,y in [('atlas',doc),('families',family)]:(R/f'{name}.md').write_text('\n'.join(y)+'\n','utf8')
if __name__=='__main__':main()
