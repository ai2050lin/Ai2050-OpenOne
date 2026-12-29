from p4748_panel import *
def tables():
    out=['# P4748 交叉干预及分母','按模型分开，主池3072行。E 为相对自然输出的55个颜色分差均方误差。第一位为末位入口状态，第二位为此前所有位置缓存，第三位为所选层末位写入。0 指自然，1 指阻断，F 指在当前状态和缓存上重算。X、Z、mean、common、embed、shuffle 用阻断受体。shift 用实测阻断写入加预测差，只作诊断。']
    def val(a):
        if a is None:return '—'
        if type(a)==float:return f'{a:.6g}'
        return str(a)
    def section(name,cols,fun):
        out.extend(['','### '+name,'','|模型|'+cols+'|','|---'*(cols.count('|')+2)+'|'])
        for k in MODELS:
            for row in fun(k):
                assert len(row)==cols.count('|')+1,(row,cols)
                out.append('|'+k+'|'+'|'.join(map(val,row))+'|')
    def field(k,label):return read(R/(k+'_'+label+'.json'))
    def main(k):return field(k,'chain')['sets']['main']
    def tests(k):
        report=field(k,'chain')
        for j,(i,t)in enumerate(report['tests'].items()):
            a=sum(j>=z for z in [4,6,11]);yield ['ABCD'[a],i,*t[:3],int(t[3]),report['passed'][a]]
    section('预设方向检验，384组等权，99.5833%区间','项|子条件|平均差|下界|上界|正向组数|整项',tests)
    section('写入向量的减误比例。分母依次为训练常数、个体零差和实际变化相对零变化。pair 直接减同色错物','组|行|嵌入|浅层|共同|个体|变化|同色差嵌入|同色差浅层|仅共同|仅个体',lambda k:([g,q['n'],*[q['skill'][j] for j in ['embed','raw','co','ind','shift','pairEmb','pair','pairC','pairI']]]for g,q in field(k,'chain')['sets'].items()))
    def effects(k):
        s=main(k);h=s['candidate'];f=s['full']
        for i,label in enumerate(field(k,'chain')['arms']):
            yield [label,s['E'][i],1-s['E'][i]/s['E'][9],s['KL'][i],h['total'][i],h['lost'],h['rescued'][i],s['protected'],h['added'][i],f['total'][i],f['lost'],f['rescued'][i],f['added'][i]]
    section('候选与全词表首位。受损为自然原对但11F变错，保护为两者均对。救回和新增伤均相对11F','臂|E|减误比例|KL|候选对|受损|救回|保护|新增伤|首位对|首位受损|首位救回|首位新增伤',effects)
    section('有符号分解。以111减000的十一色中心向量为分母，前七行的投影系数加和为1，平方范数不能相加','路径|投影系数|相对平方范数',lambda k:([g,*q] for g,q in main(k)['paths'].items()))
    section('事后训练参照变换。共同项变化相对原共同预测去训练常数后的范数','组别|共同项变化|原始误差比|名型常数|原共同|另共同|原个体|另个体',lambda k:([g,v['componentChange'],v['rawRatio'],*v['common'],*v['individual']]for g,v in field(k,'reference').items()if g!='diff'))
    def probe(k):
        for g,s in field(k,'pairs').items():
            if s['n']:
                t=s['tests']
                yield [g,s['n'],s['groups'],*[t[q][0]for q in ['actual','blocked','embed_to_alt','X_to_alt','X_to_self']],*t['lift'][:3]]
    section('事后跨名同色差方向余弦。clean 两套名称之间无共用词元，match 至少一套长度配平，exact 两套均配平，末两列为探索性95%区间','组|对|组数|实际|阻断|嵌入对异名|浅层对异名|浅层对本名|异名净增|下界|上界',probe)
    section('身份自然资格。每题型两种名称，行数为每套问法分母','属性|行|校准对|检验对|校准首词对|检验首词对|双名双问物种|三属性物种|三者严格|三者全词表',lambda k:([q,a['n']*2,*a['correct'],*a['free'],*[a['sets'][g]['n']for g in ['bothNames','allFacts','strict','free']]]for q,a in field(k,'identity').items()))
    def ids(k):
        for q,a in field(k,'identity').items():
            for name in ['assigned','matched','qualifiedPair','strictPair','sameFamilyPair','thirdOnly','strict','noOverlap','sameFamily','noCue','free']:
                z=a['sets'][name]
                if not z['n']:continue
                h=z['candidate'];three=name in ['matched','thirdOnly','strict','noOverlap','sameFamily','noCue','free']
                yield [q,name,z['n'],z['stress'],h['lost'],h['rescued'][3],h['rescued'][4]if three else None,h['rescued'][5],len(z['trueOnly'])if three else None,len(z['otherOnly'])if three else None,h['added'][3],h['added'][4]if three else None,z['E'][3],z['E'][4]if three else None]
    section('身份干预。strictPair 仅目标和干扰物三属性均通过，thirdOnly 仅第三属性要求三者均过，strict 三者三属性均过。第一行匹配不足仅测成对救援，破折号缺测','属性|组|目标种数|干扰种数|受损行|真救|同值错救|随机救|真独有|错独有|真伤|错伤|真E|错E',ids)
    (R/'tables.md').write_text('\n'.join(out)+'\n','utf8')
if __name__=='__main__':tables()
