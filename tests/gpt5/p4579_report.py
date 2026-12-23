"""Plain-text tables for review. All plots use the frozen arm order."""
from p4579_predict import *
colors='黑蓝棕灰绿橙粉紫红白黄'
def pc(x):return f'{100*x:.2f}%'
def bounds(x):return f'{pc(x[0])} [{100*x[1]:.2f}, {100*x[2]:.2f}]'
def write(name,lines):(HOME79/name).write_text('\n'.join(lines)+'\n',encoding='utf8')
def table(a,columns,rows):
    a.extend(['| '+' | '.join(columns)+' |','|---|'+'---:|'*(len(columns)-1)])
    for row in rows:
        need(len(columns)==len(row),'columns')
        a.append('| '+' | '.join(map(str,row))+' |')
    a.append('')
def render():
    items=['# ARPA11 · Aristida patula','','学名，花焦点。面板为绿，首选取 11 种颜色中的最大者。表中列出三种候选的原始组分数。','']
    causal=['# 受控替换与颜色响应','','E 从受损起点救援，F 从正常起点反向消融，EA、FA 已交换前段读取。G 为相对原始正常与受损之差的恢复率。干预增量为扣除各自起点的百分点变化。改选与本组起点比较，命中按面板花色。最后两组以另一种前段读取历史为目标。区间为按科重抽的逐项 95% 区间，单位均为百分数。','']
    checks=['# 逐组判据','','表中均为百分点与配对区间，差的区间下界大于零才算通过该格。E、EA、F、FA 需在两种模板和两组属分别成立才能外推。','']
    dyn=['# 前段读取如何改变后段计算','','各层开头只比较 A 历史不同、B 物名相同的两条轨迹。前八项为相对均方根变化。注意力为全部可见位置上的概率分布。物名权重为按头、位置和题平均的物名总概率。Gate 和 Up 份额按对称分解，符号变化按 SiLU 输出。','']
    pred=['# 新属提前预测','','每列给出对零变化的平方误差降低率。Q、K、V、KV、QKV 均从受损起点救援。AmodKV 为前段重读改变的 KV 效应。gate、up 以 EA 提供历史。paired26 额外使用同题受损流，其余只读取标明的正常流状态。最后一列为反向 KV。','']
    graphs=[];who=next(i for i,p in enumerate(plants)if p['id']=='ARPA11')*4
    for f,label in enumerate(['长','短']):
        doc=jsonread(O/f'results{f}.json')
        x=scores79(f)[who]
        out=doc['scores']['all']
        m=out['m'];cnt=out['count'];fig=[]
        for j,key in enumerate(groups):
            head=f'### {label}模板 · {key}'
            causal.extend([head,'']);items.extend([head,''])
            tags=arms+(['block']if not j%2 else [])
            def link(tag):
                if tag in arms:return x[j,arms.index(tag)]
                return x[4+j//2,8 if tag=='block'else 4*(j%2)+branches.index(tag)]
            def met(s):return m[key+'.'+s]
            def cr(s):return cnt[key+'.'+s]
            def winner(s):return colors[link(s).argmax()]
            fig.append([[[dict(historyQ='历史 Q',base='起点',rotV='旋转 V',gate='Gate',up='Up',both='Gate + Up').get(a,a),
                 *met(a),winner(a)] for a in subset] for subset in [arms,branches]])
            table(items,['操作','绿','红','白','首选'],[[a,*[f'{link(a)[i]:.4f}'for i in [4,8,9]],winner(a)]for a in tags+branches])
            table(causal,['替换项','G','干预增量','改选','命中','与目标同选'],
              [[a,bounds(met(a)),bounds(met(a+'.delta'))if a in arms else '—',cr(a)['changed'],cr(a)['hit'],cr(a)['target']]for a in tags])
            table(causal,['前段历史钳制','向另一历史恢复','投影','相对能量','改选'],
              [[a,bounds(met(a)),pc(met(a+'.proj')[0]),pc(met(a+'.power')[0]),cr(a)['changed']]for a in branches])
            if not j%2:
                table(causal,['B 变量','A 改变后增量差','用原历史分差预测新历史分差','A+B 加法预测'],
                  [[a,*[bounds(met('history.'+a+'.'+s))for s in ['deltaG','R','ab']]] for a in arms[1:8]])
        graphs.append(fig)
        for cohort in ['old','new','all']:
            checks+=[f'### {label}模板 · {cohort}','']
            def grid(keys):
                table(checks,['起点',*keys],[[g,*[bounds(doc['scores'][cohort]['m'][g+'.'+a])for a in keys]]for g in groups])
            grid(['V-K','V-Q','V-rotV','KV-V','QKV-KV'])
            grid(branches+['both-gate','both-up'])
            grid(['KVsum','pred.sum','pred.sum.adv','pred.second','pred.second.adv','GUadd'])
        t=doc['trajectory']['all']
        for k,source in enumerate(['E→EA','F→FA']):
            dyn+=[f'### {label}模板 · {source}','']
            data=np.array(t['layers'])[k]
            table(dyn,['层',*FEATURE],[[26+j,*[pc(a)for a in v[:8,0]]]for j,v in enumerate(data)])
            table(dyn,['层','物名原始','物名改变后','差值','Gate 份额','Up 份额','符号变化'],
                [[26+j,pc(v[8,0]),pc(v[9,0]),bounds(t['massDelta'][k][j]),pc(v[10,0]),pc(v[11,0]),pc(v[12,0])]for j,v in enumerate(data)])
    p=jsonread(O/'prediction.json')
    for k,label in zip(['00','01','10','11'],['长到长','长到短','短到长','短到短']):
        v=p['results'][k]
        pred.extend([f'### {label}',''])
        table(pred,['输入',*targets],[[a,*[pc(z[0])for z in v['total'][a]]]for a in p['models']])
        table(pred,['KV 预测','全体','属内','焦点差'],[[a,*[bounds(v[b][a][3])for b in ['total','within','focus']]]for a in v['total']])
    trace=['# hs[20] 到 hs[26] 的七位置递推预测','','每格为新属的 R，相对零变化。测得的正常和受损 hs[20] 之差作为输入。total 为 F−E，new 扣除 hs[20] 直通，readE 为 EA−E，readF 为 F−FA，carryF 为 F−EA，carryE 为 FA−E，interaction 为 readF−readE。','']
    for src in range(2):
        result=jsonread(O/f'transition{src}.json')
        for dst in range(2):
            t=result['results'][str(dst)]
            trace.extend(['### '+['长','短'][src]+'到'+['长','短'][dst],''])
            table(trace,['预测式',*result['labels']],[[lab,*[pc(a[0])for a in row]] for lab,row in zip(result['methods'],t['g'])])
            table(trace,['目标','带均值的联合式','联合式减均值','联合式减同位置带均值'],[[lab,bounds(t['g'][4][j]),bounds(t['affineMinusMean'][j]),bounds(t['affineMinusOwn'][j])]for j,lab in enumerate(result['labels'])])
    write('transition.md',trace)
    mix=jsonread(O/'mix.json')['estimated']
    follow=['# 探索性复核 · Q 在已有 KV 时的增量','','前段历史改变前后，同样比较 QKV 与 KV。分数位移的范数除以全题组 F 与 E 分差的范数，剩余误差下降以 KV 当时距目标的误差为分母。差为前减后。','']
    for f,lab in enumerate(['长','短']):
        v=jsonread(O/f'contrast{f}.json')['data']
        follow.extend([f'### {lab}模板',''])
        table(follow,['组','位移原值','位移改变后','原剩余恢复','改变后剩余恢复','配对差'],[[a+' '+j,*[bounds(z[j][k]) for k in ['beforeNorm','afterNorm','beforeRelG','afterRelG','relGdiff']]]for a,z in v.items()for j in ['E','F']])
    follow+=['### 用其他替换条件下的 Q 效应预测已有 KV 后的 Q 效应','','训练旧属，测试新属。下表只预测 Q 的额外分差。各列用原始 Q 效应、二阶式、三系数共享拟合、按四种历史分别拟合，均与零增量比较。单独预测完整 QKV 的数值见 analysis/mix.json。','']
    for i,u in mix.items():
        follow.append('训练模板 '+i+' 的共享系数为 '+', '.join(f'{a:.4f}' for a in u['shared'])+'。0 为长，1 为短。')
        follow.append('')
        table(follow,['测试与历史','只用 Q','二阶预测','共享拟合','分组拟合','分组减共享'],[[dst+' '+key,*[bounds(t['residual'][k][j])for k in ['one','second','shared','conditional','conditional-shared']]]for dst,t in u['tests'].items()for j,key in enumerate(groups)])
    write('supplement.md',follow)
    for name,rows in [('effects',causal),('criteria',checks),('dynamics',dyn),('forecast',pred),('example',items)]:write(name+'.md',rows)
    template=Path(__file__).with_name('p4579_plot.html').read_text(encoding='utf8')
    write('qkv-history.html',[template.replace('__DATA79__',json.dumps(graphs,ensure_ascii=False))])
if __name__=='__main__':render()
