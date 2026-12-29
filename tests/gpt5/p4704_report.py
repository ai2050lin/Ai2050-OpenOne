from p4704_panel import *
import json
tags=list(MODELS)
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def fmt(v):return f'{100*v:.2f}'
def val(v):return fmt(v[0])
def ci(v):return f"{val(v)} [{fmt(v[1])}, {fmt(v[2])}]"
def sub(tag,k):return read(R/f'{tag}_{k}.json')
def make():
    sections=[]
    def add(a):sections.append(a)
    add("""### 测试目标

同一对物体只改指向，六个连续位置如何选择物名、传递内容、压低未选物体的写入？P4703 改物名看到重生成端衰减。本轮改指向，检验查询、键值配对和背景竞争。正式区分 B15 起的输入预报、层内受控干预和利用已测干预补另一格。

### 测试输入文本

模板为两句 The {标签} object is the {物名}. 加一句 This is a description of two objects.（前置或后置），接 {Focus on / Look at} the {指向} object. What color is it? The answer:。左右或大小、实验物先后、两标签分配和指向各二级。测试索引 367 与 366 的原文为

`The left object is the plum slice. The right object is the iron spoon. This is a description of two objects. Look at the right object. What color is it? The answer:`

`The left object is the plum slice. The right object is the iron spoon. This is a description of two objects. Look at the left object. What color is it? The answer:`

原料 P4702 每组三名中取第一实验物和参照，训练 32 组 Focus on，测试另 32 组 Look at。每模型 2048 个自然提示，测试 1024 个方向，共 512 对换指向。全名在训练测试间不重合，子词可重复。物体以前使用过，新的是组合与机制条件。原单问 Here is the iron spoon. What color is it? The answer: 等来自 P4702。无颜色提示。

### 修改方案

Qwen3-14B、GLM-4-9B-Chat-HF 和 Meta Llama-3.1-8B 基础版按 HANDOFF 串行。原生零基 B0–39、0–39、0–31，全头。在 Qwen 例中物名 5–6、13–14，指向 27，六处 28–33（object . What color is it），末四 34–37。GLM 偏移 +2、Llama +1。六处以原 Q/K 归一化和旋转位置计算，四个物名词片以外的可见位置统称背景，含指向词和六处自身的可见部分。对每一层每个头设 S 为四个物名分数，L 为背景 logsumexp，U 为背景组内 softmax 加权 V。精确合成为 softmax([S,L])·[V名,U]，再经 O。在两个真实指向间逐项交叉 F(S,L,U)。同物只换指向，物名早于指向词，K/V 保持不动。X(Q,K,V) 固定背景 L,U，只换物名侧 Q，独立对调两名的两片 K 和 V，K 在旋转之前换、保留目标位置。另换完整 Q、背景 K、背景 V。

对每一格逐块固定指定自然来源的注意力输出，重算六处残差和 MLP。B14 起原接收者末四读取该格重新生成的六处 V，其余缓存保持原值。物名 K/V 对调只供六处读取。全程不动权重。原接收者读自然反指的六处 V 为 target。它与全文自然改指分开，F111 与 target 一致属于回放检查。GLM 额外保留其块内两处输出归一化。

### 对照与判定标准

协议见 protocol.md、seal.json。原样、前置名 K/V、RoPE、注意力重建、反指回放和旧分数误差均须小于 .005，状态相对 1+原值绝对值。按组 4000 次重抽，95% 区间不作多重校正，32 组约能分辨 0.51 个配对标准差。单问首选互异行要求两个指向分别对本物和另一物的净命中优势下限正。每因素按六种接通次序平均的 R 增量、从全开拔掉时的 R 损失均下限正才称有贡献。单项 R≥80% 且下限正才算高复现。主反转为原名段 Q 投影下限正、换 V 后上限负。诊断见 diagnostic.md。

### 计算过程

末位取 48 个词元变体分组成 11 色，每组 logsumexp。例中先用 red−black。F000 的 14.26573−17.09208=−2.82635，F100 的 16.40218−12.23419=4.16799，变化 +6.99434。只换 K 时从 3.69453 到 −2.88888，只换 V 时从 4.03720 到 −2.72454，配套交换时从 −2.65009 到 4.28775。完整自然改指为 4.78017，target 为 4.84646。图见 case.png。例子按结果选来讲方向，颜色为模型偏好，未审定真实物体颜色。

令 x 为原样，t 为 target，y 为各处理，均对十一色逐行减均值。R=1−Σ‖y−t‖²/Σ‖t−x‖²。p=Σ〈Δy,t−x〉/Σ‖t−x‖²。对换名段 Q 时，Δy 是固定同一 K/V 条件下反指 Q 减原 Q。对自然复现一列用全文反指代替目标。报百分数，贡献以百分点计。

### 结果及意义
""")
    def table(head,fn):
        add('| 模型 | '+' | '.join(head)+' |\n|---|'+'---|'*len(head)+'\n'+'\n'.join('| '+name+' | '+' | '.join(map(str,fn(tag)))+' |'for tag,name in zip(tags,names)))
    stats={t:sub(t,'stats')['all']for t in tags}
    add('**行为与受控六处转送。** 单问首选异色方向数为分母。末两列为各自复现目标的 R%。')
    def gate(t):
        s=stats[t];g=s['gate']['both'];d=sub(t,'diag')['qualified']
        return [f"{g['hit']} 对、{g['miss']} 反 / {g['n']}",ci(g['adv']),f"{d['hits']['target']}/{d['n']}",ci(s['effect']['target']['nat']),ci(s['effect']['Qall']['R'])]
    table(['自然双物指向','净优势','双指向合格后换对','六处转送复现自然','整 Q 复现转送'],gate)
    for t in tags:
        bad=[k for k,v in sub(t,'stats').items()if not v['gate']['pass']]
        add(f"{t} 未过行为门的格（关系×填充×语序二进制编号）为 {bad or '无'}。组内子格不过时，只描述该格响应。")
    add('**选择与背景。** 单换复现率和全部次序分解见 route.png 与 margins.png。S 为四个物名词片的打分，L 为非物名总竞争，U 为非物名内部归一化内容。U 由 Q、K、V 一起决定，与单换非名 V 是两项处理。')
    table(['S','L','U','S+U','非名 K','非名 V'],lambda t:[val(stats[t]['effect'][k]['R'])for k in ['F100','F010','F001','F101','bgK','bgV']])
    table(['S 平均贡献','L 平均贡献','U 平均贡献','拔掉 S 损失','拔掉 L','拔掉 U'],lambda t:[ci(stats[t]['parts'][k][m])for m in ['marginal','drop']for k in 'SLU'])
    add('**两名配套关系。** Qwen 触发追加假设，GLM 与 Llama 在新端点产生前锁定 paired.md。Dkv 为固定交换方式下改动名段 Q 引起的十一色变化。下表为 p%，最后两列为四种符号逐行均对的计数及其在双指向合格方向中计数。')
    table(['不换','单换 K','单换 V','双换','全体','双合格'],lambda t:[ci(stats[t]['projections'][k])for k in ('orig','K','V','KV')]+[str(sub(t,'pair')['rows'])+'/1024','/'.join(map(str,sub(t,'pair')['qualified']))])
    add('C=(D00−D10−D01+D11)/4，E=4Σ‖C‖²/ΣkvΣ‖Dkv‖²。预测 D11 用 (D00−D10−D01)/3，对照 D00 与 D10+D01−D00。要求 E≥80% 且下限>50%，四个投影区间按序 +−−+。补格增益另要求 R 为正且同时胜两个对照。方向关系不保证精确幅度。')
    table(['E','三格预报 R','复制 D00','线性相加','结构通过','补格增益通过'],lambda t:[ci(sub(t,'pair')[k])for k in ('E','R','copy','add')]+[sub(t,'pair')[k]for k in ('passed','useful')])
    add('**自然抑制。** 每层记录六处实验名两片通过注意力权重和 O 投影后的分量，GLM 在额外输出归一化之前。按窗口汇总未选除以选中平方和，末列为同窗口头平均注意力份额比。两者量纲不同。例中 Qwen B26 铁勺写入范数 33.9279，改问李子后 6.1713。')
    def off(t):
        a=sub(t,'layers');o=a['off'];key=f"14-{len(a['ratio'])-1}"
        return [val(o[j]['energy'])for j in ['0-7','8-13','14-19','20-25','26-31']]+[ci(o[key]['energy']),ci(o[key]['mass'])]
    table(['B0–7','8–13','14–19','20–25','26–31','14 至末能量','14 至末份额'],off)
    add('**提前预测。** 内部按位置余弦核分别平均双物名、指向词、六处，三组均权，G+G²（逐元素平方），核中心化，岭 .05。每个输入仅使用该层及其可见文本，在前32组学未来层强度。后32组上取 B15 到末块各层平方误差除训练均方，再求和，以训练均值预报的误差作分母。各行依次为物名 O 写入长度、换指向 O 差向量长度、换指向六处 V 差长度，均合并六处。主判为 R 正且相对模板和 hs0 的提升区间下限均正。')
    for k,what in [('A','物名 O'),('dA','换向 O 差'),('dV','换向六处 V 差')]:
        add('**'+what+'**')
        def pred(t):
            v=sub(t,'pred')[k];a=sub(t,'offset')[k]['h14']
            return [val(v['point'][m])for m in ('frame','h0','h8','h14')]+[v['gains'][m]['passed']for m in ('h8','h14')]+[ci(a['R']),a['gain']]
        table(['模板','hs0','hs8','hs14','8过','14过','补充14相对模板','补充过'],pred)
    add('补充 offset.md 在 Qwen 主结果之后、其他两模型出结果前冻结。先预报训练格均值，再用各格去均值的特征预测残差。只用无标签测试输入，但须同格整批物体。补充过表示相对模板与同法嵌入的增量下限均正。Qwen 示例 B26 写入预测分别为模板 27.0848、hs0 14.4149、hs8 16.0842、hs14 24.4076，实测 33.9279。')
    add((R/'interpretation.md').read_text('utf8').strip())
    add("""### 运行与复核

用户指定本机离线，跳过中心，未更新 3D 客户端。HEAD 4cf790797bfc30ef4e8554fbc570b4892d730df6，工作区含已有改动。预查复用 P4702、4703 材料与校验，重验 P4703 清单和 P4697 本地模型文件。5 GiB 盘预算。实际读取为本机 RTX 5080，原生非量化 BF16，按层 FP32，SDPA 自然前向和末四，六处分组计算。细节、种子、首次分词和环境见各 tag.json、q/g/l 的 plan.json 与 progress.log。""")
    for tag in tags:
        add(tag+' '+(R/tag[0]/'progress.log').read_text('utf8').strip().splitlines()[-1]+'，数值校验最大误差 '+str(max(read(R/tag[0]/'audit.json')['errors'].values())))
    add("""入口 tests/gpt5/p4704_*.py，依次 panel、run（三个模型串行）、score、predict、detail、pair、offset、audit、recheck、charts、case、report。python -u tests/gpt5/p4704_run.py 是实际运行入口，禁止覆盖原锁与输出。离线复算用 python tests/gpt5/p4704_audit.py 和 python tests/gpt5/p4704_recheck.py。本机异公式复算 55 个分差、跨格贡献、预测核、符号和强度，未作独立节点复现。数值入口 tests/gpt5/result/p4704/，按 final.json 核验。arms.npz 为自然及干预十一色，trace.npz 的 obs 顺序为两名写入、联合、两名单独换向写入差、完整注意力差、两名份额、六处 V 差，energy 为相对原样能量、对转送误差和目标能量。gram*.npy 保留11位置相似度以便脱离 GPU 复算，未保存全激活。逐行见 case_results.jsonl，统计区间见 *_stats.json、*_layers.json、*_pred.json、*_diag.json、*_pair.json、*_offset.json。脚本与所有正式结果保留，清理本轮绘图字体临时缓存。""")
    (R/'README.md').write_text('\n\n'.join(sections)+'\n',encoding='utf8')
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for t in tags:
            for i,line in enumerate((R/f'{t}_cases.jsonl').read_text('utf8').splitlines()):
                row=json.loads(line)
                f.write(json.dumps(dict(model=t,row=i,prompt=row['prompt'],control=row['other'],winner=row['winners']['F000'],target=row['winners']['target'],source=t+'_cases.jsonl',errorQ=row['error']['Qall']),ensure_ascii=False)+'\n')
    write(R/'conclusion.json',dict(phase=4704,status='local_recomputed',notes=(R/'interpretation.md').read_text('utf8'),models={t:dict(technical=read(R/'audit.json')[t],pair=sub(t,'pair'),gate=stats[t]['gate'],factors=stats[t]['parts'],pred={k:sub(t,'pred')[k]['gains']for k in ['A','dA','dV']})for t in tags}))
if __name__=='__main__':make()
