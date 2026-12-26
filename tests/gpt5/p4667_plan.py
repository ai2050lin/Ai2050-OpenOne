from p4667_base import *
import hashlib,sys
from collections import Counter
protocol="""# P4667 · 2026-12-26 · P4666 设计的双模型实现
Qwen3-14B 及 GLM4-9B-Chat-HF 原始快照、FP32 分层 CUDA，模型串行，各次预算 2–12 分钟，磁盘 12 GiB。P4563 的全部 skin/flesh 对与 P4627 的 two/order 全部物体，每株问三属性。家族确定性留出。已有物体，新干预。开发仅 A 后置。主测 B 后置，A 后置为改写对照，B 前置为属性可见对照。Unknown 估计无物名答题率，叶序另需在同属异值配对胜错配。答案不存在时只记机制。等长同前缀后置题严格共用 B12 物名末片写入。各问位统一取末冒号。校验位置、共用写入与无干预缓存重放，误差门 .005。
U 取开发集 B12 物名末片跨物体变化的写入强度前 256 个原生 MLP 单元，消融为压到开发均值。同物后置题强制使用同一修正向量。追踪每层末位的乘积变化。B20/28/34 各自单独检验。D 取开发集中 U 引起的单元变化绝对值相对其他问题更强的每问题 64 个，按下投影列范数加权，五组互斥。另取共同强响应 64、天然活跃 64。比较同一上游干预，末位 D 恢复到天然，以及从天然反向改为受损值。两背景各自使用原模型因果前缀和最后位置计算。局部写入等幅对照把 7 组末位实际残差修正缩至每题最小范数，另设 3 个等幅随机方向。等幅仅问方向作用。保存无变化钳制和末位重放误差。组索引在开发后冻结。
主要判据为 B 后置的 11 色去均值恢复向量 RMS 对角减同域其他 D 的均值，按对象合并、按属或科重抽 5000 次。另按固定红减绿、opposite 减 alternate、前后向一致、等幅和有真值时原正确行为分账。三层两模型六个主比较用 99.167% 区间。仅主对比过零且改写同向支持题型依赖，超出对照、行为充分且两模型同向才升级为语义特异候选。任务标签仅表示提问，不得作为答案。预报冻结开发集各题平均有符号响应，和同域公共均值、零对照。将条件选组与固定群、同域最优固定群按同样 64 单元调用预算比较，单列字典大小。不能从结果推出最省参数。20 个皮瓤对象的子集只作探索，按独立家族 10/40 估双侧未校正标准化效应约 .89/.44 才有 80% 功效。无独立锁箱。"""
def build():
    check_write(B,12<<30)
    assert sha(bank)==read(bank.parent/'index.json')['files']['bank.json']
    assert not (B/'panel.json').exists()
    (B/'protocol.md').write_text(protocol,'utf8')
    pairs={}
    for r in read(bank)['rows']:
        if r['key'].startswith('P4440-') and r['part'] in ['skin','flesh']:
            obj=pairs.setdefault(r['label'],dict(name=r['label'],family='food/'+r['family'],truth=[None]*2))
            obj['truth'][roles.index(r['part'])]=r['gold']
    food=list(pairs.values())
    assert len(food)==20
    plant=[]
    for pair in read(plants)['pairs']:
        if pair['panel']=='alias':continue
        for obj in pair['objects']:
            plant.append(dict(name=obj['names'][0],family='plant/'+pair['group'],truth=obj['truth'],source=obj['ref']))
    assert len(plant)==146
    items=food+plant
    for group in [food,plant]:
        families=sorted({v['family']for v in group},key=lambda x:hashlib.sha256(('4667'+x).encode()).digest())
        dev=set(families[:len(families)//3])
        dev.discard('food/Citrullus')
        for obj in group:obj.update(dev=obj['family'] in dev,domain='food'if group is food else 'plant')
    assert len({o['name']for o in items})==len(items)
    print(Counter((o['domain'],o['dev'])for o in items))
    write(B/'panel.json',items)
    questions=['skin color','flesh color','flower color','leaf color','leaf arrangement']
    for tag,folder in [('qwen',Q),('glm',G)]:
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        seq=[]
        for frame in ['A','B','pre']:
            for i,ob in enumerate(items+[dict(name='Unknown',domain='null',truth=[None]*5,dev=False)]):
                if ob['dev'] and frame!='A':continue
                label=ob['name']
                for k,gold in enumerate(ob['truth']):
                    role=k+(2 if ob['domain']=='plant'else 0)
                    cue=('Target' if frame=='A' else 'Query')+': '+questions[role]
                    tail='Answer:' if frame=='A' else 'Result:'
                    pref=(cue+'\n' if frame=='pre' else '')+'Item:\n'
                    text=pref+label+'\n'+(''if frame=='pre'else cue+'\n')+tail
                    ids=tok.encode(text).ids
                    pos=len(tok.encode(pref+label).ids)-1
                    assert tok.decode(ids[len(tok.encode(pref).ids):pos+1])==label
                    assert tok.decode(ids[-1:])==':'
                    seq.append(dict(i=i,role=role,frame=frame,dev=ob['dev'],text=text,ids=ids,pos=pos,gold=gold))
        for i in range(len(items)+1):
            part=[r for r in seq if r['i']==i]
            assert len(set(len(r['ids'])for r in part))==1
            assert len(set(tuple(r['ids'][:r['pos']+1])for r in part if r['frame']!='pre'))==1
        print(tag,len(seq),max(len(r['ids'])for r in seq))
        write(B/(tag+'.json'),dict(rows=seq,order=[tok.encode(' '+v,add_special_tokens=False).ids for v in ['alternate','opposite']]))
def freeze():
    assert (B/'source.json').exists() and not (B/'seal.json').exists()
    files=[B/k for k in ['protocol.md','source.json','panel.json','qwen.json','glm.json']]
    files.extend(code/f for f in ['p4667_base.py','p4667_plan.py','p4667_run.py','p4612_base.py','p4609_stream.py','p4609_panel.py'])
    write(B/'seal.json',{str(k.relative_to(ROOT)):sha(k)for k in files})
if __name__=='__main__':(build if sys.argv[1]=='build' else freeze)()
