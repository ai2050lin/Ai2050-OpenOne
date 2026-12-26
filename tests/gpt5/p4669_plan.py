"""Cross directives and attribute order within identical token multisets."""
from p4669_base import *
from collections import Counter
import sys

protocol="""P4669 · 2026-12-26 · 完全离线
Qwen3-14B、GLM4-9B-Chat-HF 串行 FP32，RTX 5080，每模型预算 30 分钟，D 盘预留峰值 42 GiB，按块记录。沿用 P4668 panel，旧干预无法分离关键词与焦点。对皮肉、花叶两色及叶序/花季三对做两种语句。A 的 Use/Ignore 换至 B 的 Select/Skip，并替换属性词。每个物名每种模板交叉两个属性次序×两种目标，词元计数严格相同，分离目标、属性次序与指令次序。换词同时改变多个词，仍有角色词共现捷径。旧对象新条件。训练仅在旧 98 株 A 拟合，迁移 B 到 80 株学名或俗名。36 同色对用于跨名，另留全部 40 对。无名基线与有标签题分开。两类非色事实使用自己的词项和读数，未标不判。
在末冒号天然状态，固定红减绿，计算 B39 到 B20 逐层末位梯度，前缀 K/V 固定，逐块反向等于该末位偏导。钩取注意力后、MLP 前残差，梯度增量依链式法拆为注意力与 MLP 两部分。位置不变时用同物四格对称差提取焦点分量。主试旧 98 株按来源组交叉拟合 A 的焦点方向，B 留出组按两种属性次序分别做配对定向，要求两种次序都正确。B20/28/34 两模型共六项按 49 来源组重抽 10,000 次，99.167% 区间下界过 50% 且新增两名称均过 50% 才支持跨问稳定调用。50% 为保守对照，单顺序机会 50%，两问同时对的零假设不假设独立。梯度是事后测量，不当作输入预报。B34 对 36 对同色，跨名真物与同组错物比较去共同焦点后的梯度与神经元响应，按来源对重抽，身份探索不与题型混用。其余终点均探索。
固定自然前缀，独立在三个层末交换同一模板、同属性次序、相反提问焦点的末位状态。比较状态继承和后续读取的对称投影。中点钳制消去末位焦点差。恢复 P4667 冻结群在两个焦点下的局部写入半差，五个题型组联合、共同、活跃与等幅随机方向为对照，完整状态恢复为正控。统计原问题到中点的分差、救援及副作用，端点用十一色去均值和原答对题的标签边界。固定方向正负试探检验局部敏感度。无干预重放分数误差门 .005。跨问梯度可分但行为不过无名或救援未胜对照时，停在问题依赖层面。无预设层位转折。
"""
frames=[
    ('Use','Ignore',['skin color','flesh color','flower color','leaf color','leaf arrangement','flower season']),
    ('Select','Skip',['peel color','pulp color','blossom color','foliage color','leaves arrangement','bloom season'])]
def build():
    check_write(B,42<<30)
    assert not (B/'protocol.md').exists()
    panel=read(OLD/'panel.json')
    tasks=[]
    for i,v in enumerate(panel):
        if v['kind']=='food':pairs=[0]
        elif v['kind']=='season':pairs=[4]
        else:
            pairs=[2]
            if v['truth'][2] is not None or v['family']=='null':pairs.append(4)
        for start in pairs:
            tasks.append(dict(i=i,role=start,**v))
    print(Counter((v['kind'],v['role'])for v in tasks))
    for tag,folder in [('qwen',Q),('glm',G)]:
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        rows=[]
        for j,task in enumerate(tasks):
            prefix=('New South Wales, Australia.\n' if task['kind']=='season' else '')+'Item:\n'+task['name']
            head=tok.encode(prefix).ids
            for frame,(yes,no,words) in enumerate(frames):
                block=[]
                for order in (0,1):
                    for focus in (0,1):
                        keys=[yes,no] if order==focus else [no,yes]
                        pair=words[task['role']:task['role']+2][::1-2*order]
                        question='\n'.join(k+': '+p for k,p in zip(keys,pair))
                        text=prefix+'\n'+question+'\nResult:'
                        ids=tok.encode(text).ids
                        assert ids[:len(head)]==head and tok.decode(ids[-1:])==':'
                        block.append(ids)
                        rows.append(dict(task=j,frame=frame,order=order,focus=focus,ids=ids,text=text,pos=len(head)-1))
                assert all(sorted(v)==sorted(block[0])for v in block),block
                assert all(sum(a!=b for a,b in zip(x,y))==2 for x,y in [(block[0],block[1]),(block[2],block[3])])
            assert len({len(v['ids'])for v in rows[-8:]})==1
        print(tag,len(rows),max(len(v['ids'])for v in rows))
        write(B/(tag+'.json'),dict(rows=rows,extra=read(OLD/(tag+'.json'))['extra']))
    write(B/'tasks.json',tasks)
    (B/'protocol.md').write_text(protocol,'utf8')
def freeze():
    docs=[B/k for k in ['protocol.md','source.json','tasks.json','qwen.json','glm.json']]
    docs.extend(code/k for k in ['p4669_base.py','p4669_plan.py','p4669_run.py','p4668_run.py','p4667_run.py','p4612_base.py','p4609_stream.py','p4609_panel.py'])
    for tag in 'qg':
        docs.extend([P/'p4667'/(tag+'d')/'freeze.npz',OLD/tag/'effects.npz',OLD/tag/'audit.json'])
    assert not (B/'seal.json').exists()
    write(B/'seal.json',{str(path.relative_to(ROOT)):sha(path)for path in docs})
if __name__=='__main__':
    (build if sys.argv[1]=='build'else freeze)()
