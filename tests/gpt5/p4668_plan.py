from p4668_base import *
from collections import Counter
import sys

seasons=P/'p4619/rows.json'
protocol="""P4668 · 2026-12-26 · 本地预注册
沿用 P4667 的 B12 上游和 B20、28、34 七组，不重排。复核 P4667 的后置 B，加问花季。增加 P4627 alias 80 株各两名及 P4619 新南威尔士单季标签每季 30 株，未知值不判事实。两种新面板只对本次干预新，历史均有暴露。每组含 Unknown。保持同物跨问等长、同物名写入、末冒号读出。旧株与新增面板分开。主比较旧植物花色与叶色，新面板看方向复现。叶序、花季用自己的端点另判。词面、命中率、深度和效应大小为替代解释。
Qwen3-14B 后 GLM4-9B，CUDA FP32，逐模型预算 25 分钟，预留 12 GiB，运行器按层检查。真实上游均值消融、受损背景。取 P4667 五题群合并 320 单元的末位天然减损伤写入 w，外加共同群、活跃群各 64。对每模型固定开发 B20 合并群写入范数中位数为全程剂量。跨问交换等幅方向。三层来源池分别独立生成并送到三个层末。用 B20 同对象同问题方向固定跨深度。局部群另用三个各自固定的随机置换加符号翻转，保留角度。开发 B20 共同群平均方向与三条固定高斯方向分别正反干预。额外七组按题原方向等幅注入，绘制属性图。以旧 B34 原量花群加回复核历史端点。先跑天然与受损前向，存受损末位终态。重放受损前缀，将修正传播 0/2/5 或全部剩余层。截断时取扰动分支减同长度未动分支，加回受损终态继续真实末归一化和读出。全长同法并对照自然端点。误差门 0.005，原量复现核对旧题。截断只隔离新增响应的传播长度，保留原前向。不同层间方向搬运是反事实。
主尺为红减绿的四格 F，写入和读取各取两顺序平均，主指标为写入项沿总差的投影份额。P4667 为七组原量分开，新增主指标为五题组合等幅。主比较 B34 减 B20 的份额变化，全程、同 5 层、同 5 层再扣同几何随机对照，各按原家族成组配对重抽 5000 次，两模型六比较 99.167% 区间，仅末项都高于零并在新增面板同向才支持特定方向在深层有额外作用。每模型 49 家族粗略只能检出配对标准效应约 .50，分式以区间判。11 色去均值向量、跨问绝对效应、修正与反向响应、固定向量的两问读取差异、行为与图谱为探索。若固定方向也重现趋势，优先解释为后续计算变化。不同层权重、激活和几何不可完全互换，不外推为身份机制或最优压缩。"""
def build():
    check_write(B,12<<30)
    assert not (B/'protocol.md').exists()
    assert sha(seasons)==read(P/'p4619/final.json')['files'][seasons.relative_to(ROOT).as_posix()]
    panel=[]
    for item in read(OLD/'panel.json'):
        if not item['dev']:
            truth=item['truth']
            panel.append(dict(name=item['name'],family=item['family'],kind=item['domain'],truth=truth+[None] if len(truth)==3 else truth))
    for pair in read(plants)['pairs']:
        if pair['panel']=='alias':
            for obj in pair['objects']:
                for i,name in enumerate(obj['names']):
                    panel.append(dict(name=name,family=pair['group'],kind=['latin','common'][i],identity=obj['ref'],truth=obj['truth']+[None]))
    for j in range(4):
        selected=[r for r in read(seasons)if r['kind']=='flowering_time' and r['answer']==j and r['frame']==0][:30]
        assert len(selected)==30
        for r in selected:
            panel.append(dict(name=r['name'],kind='season',family=r['name'].split()[0],truth=[None,None,None,j],code=r['code']))
    for kind in ['food','plant','season']:
        panel.append(dict(name='Unknown',family='null',kind=kind,truth=[None]*(2 if kind=='food'else 4)))
    print(Counter(r['kind'] for r in panel))
    write(B/'panel.json',panel)
    qs=['skin color','flesh color','flower color','leaf color','leaf arrangement','flower season']
    for tag,folder in [('qwen',Q),('glm',G)]:
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        rows=[]
        for i,v in enumerate(panel):
            pre=('New South Wales, Australia.\n' if v['kind']=='season'else '')+'Item:\n'+v['name']
            ids=tok.encode(pre).ids
            left=len(rows)
            for offset,gold in enumerate(v['truth']):
                role=offset+(0 if v['kind']=='food'else 2)
                text=pre+'\nQuery: '+qs[role]+'\nResult:'
                inp=tok.encode(text).ids
                assert inp[:len(ids)]==ids and tok.decode(inp[-1:])==':'
                rows.append(dict(text=text,i=i,pos=len(ids)-1,ids=inp,role=role,gold=gold))
            assert len({len(r['ids'])for r in rows[left:]})==1
        extra=read(OLD/(tag+'.json'))['order']+[tok.encode(' '+v,add_special_tokens=False).ids for v in ['spring','summer','fall','winter']]
        assert all(len(v)==1 for v in extra)
        print(tag,len(rows),max(len(v['ids'])for v in rows))
        write(B/(tag+'.json'),dict(rows=rows,extra=extra))
    (B/'protocol.md').write_text(protocol,'utf8')
def freeze():
    assert not (B/'seal.json').exists()
    paths=[B/k for k in ['protocol.md','source.json','panel.json','qwen.json','glm.json']]
    paths.extend([code/k for k in ['p4668_plan.py','p4668_base.py','p4668_run.py','p4667_run.py','p4612_base.py','p4609_stream.py','p4609_panel.py']])
    paths.extend([seasons,OLD/'final.json',plants])
    write(B/'seal.json',{str(k.relative_to(ROOT)):sha(k)for k in paths})
if __name__=='__main__':
    (build if sys.argv[1]=='build' else freeze)()
