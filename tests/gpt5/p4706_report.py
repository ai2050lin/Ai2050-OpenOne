from p4706_score import *
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def num(q):return f'{q:.4f}'
def ci0(x):return f'{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]'
def pt(x):return f'{100*x[0]:.2f}'
def pct(x):return f'{100*x[0]:.2f} [{100*x[1]:.2f}, {100*x[2]:.2f}]'
def yn(b):return '通过' if b else '未过'
def report():
    def get(kind):return {k:read(R/f'{k}_{kind}.json')for k in MODELS}
    stats=get('stats');identity=get('identity');diag=get('diag')
    audit=read(R/'audit.json')
    b=[];add=b.append
    def table(cols,rows):
        add('\n'.join(['| '+' | '.join(cols)+' |','|'+'---|'*len(cols)]+['| '+' | '.join(map(str,row))+' |'for row in rows]))
    def three(cols,fn):table(['模型']+cols,[[m]+fn(k)for m,k in zip(names,MODELS)])
    doc=read(R/'qwen.json')
    add("""### 测试目标

P4706 检验同一物体对跨两种提示能否复用颜色变化方向，能否从词嵌入、hs[8]、hs[14] 提前生成方向、作用增益与正交剩余。固定等幅写入，交叉接收状态。三物组独立检查没有原词重复时的指向选择。本地离线，跳过中心，未动客户端或 3D 图谱。

### 测试输入文本

P4705 前32组 Focus on 的512条训练标签复用，前14块重取与测试组的相似度。用 P4702 的词库组合96个相对该面板未见的全名，三模型均为两片。每组3名，双物使用首尾两名。每组同一物名对取4个原布局、2个新动词短语、双指向，共512行。说明句在开头或两物之后，关系为左右或大小，动词 Think about 或 Point to。模板为 The {标签} object is the {物名}. 两次，加说明句与 {动词短语} the {指向} object. What color is it? The answer:。物体组内因素部分混叠。实际 Qwen 索引0、1、2、3 依次如下。""")
    for row in doc['rows'][:4]:add(chr(96)+row['text']+chr(96))
    add('单问校准和三物原词、近义对照如下。三物用三个同构物名句，指向由 Look at 引出。')
    for row in [doc['cal'][0],doc['cal'][2],doc['three'][0],doc['three'][9]]:add(chr(96)+row['text']+chr(96))
    add("""标签和指向的词元无交集仅针对近义词本身。大小 small/medium/large 对 tiny/average/big，温度 cold/warm/hot 对 chilly/mild/heated，情绪 happy/sad/angry 对 glad/unhappy/mad。另有各族等长字母匹配 A–C、D–F、G–I 和前文保留原词、无映射地问 X/Y/Z。组内物体顺序固定，跨组随机，独立抽取标签排列再轮换归属。32组×3族×4模式×3归属×3指向=3456题，另96条单问。每模型4064条新输入。全部为构造性指向任务，单问首选是模型行为参照，无自然事实真值担保。某些组合如 wooden cable 以及无生命物的情绪标签可能不自然。

### 修改方案

Qwen3-14B、GLM-4-9B-Chat-HF 的 B0–39 与 Llama-3.1-8B base 的 B0–31，均零基。第一例 Qwen 两物位置13–14、21–22，指向27，六处28–33为 object . What color is it，末四34–37；三物多5–6。GLM 偏移+2，Llama +1。原模型 BF16 权重逐层转 FP32，CUDA SDPA，六处显式注意力，全部干预仅在内存。

双物在每块保留各接收题自然注意力来源，只在六处把所有头对两段物名的打分换为反指分数，累加至该路径残差并重算 MLP 与后续 V。背景组内加权内容替换另用于确定可比较幅度。B14 至末块每层六处全 KV 头联合配平，取两路径 V 变化范数的较小值，S 系列正负0.10步。完整换指 d 转送反指的自然六处 V。末四从本题 hs14 起算，其它前缀缓存固定，末四自身逐层重算。四格另取两问法配平幅度的较小值，同一接收状态加减本问或另问的物名打分路径增量。两问法均保持原始基点。接收效应包括末四初态、自然缓存和工作点，不能归到单个神经元。

三物沿用 P4705 单换 V 的正逆循环，只有六处看到轮换后的物名 V，B14 后末四按同一规则接收六处结果。自然三种指向给出正逆转送目标。P4705 已验证同步重排恒等式，本轮不重复。无梯度更新。

### 对照与判定标准

封存范围见 protocol.md、analysis_lock.md、seal.json、extra.json。每模型在 B14 测试响应生成前锁定预测。仅用两指向的可见前缀状态、已知槽位、版式和词元重复规则，禁止输入测试颜色、转送结果或实际作用。512个训练实例按16个格均值加核岭残差，正则系数.05。按32个测试物体组重抽4000次，种子4706，95%区间未作多重校正。约能检出0.51个配对标准差。R=1−测试误差平方和/相对训练均值的误差平方和。通过需 R 正、与模板和同法 hs0 的配对差下限都正。两问法差以预测零作参照。双物两向须在单问首选不同的行中，本物命中减另一物命中的净值下限均正。四格从接收与输入占比差的区间判断相对贡献。三物须净命中、正逆内积 C 的下限及各自相对无匹配的差值下限均正。技术回放容差.005，核算容差.0001。

核的符号由问题指向词元是否等于第一物名槽标签生成。按对象槽对齐物名的四位置余弦均值 N、两物相对向量核 D 和标签方向积 s，主核包括归一化的 sD 与 sN，再加0.5倍反指差核、0.25倍的 G、逐元 G² 与 sD×G 项（按训练对角均值缩放）。代码中 G 取 N、指向词、六处与两张差分平面合并后的八项均值三者平均。实现复查后保留原核，并另报严格六位置对照，见 kernel_note.md。显式符号和版式来自受控设计。主检不能视作模型自主生成了这个符号。

### 计算过程

48个候选词元变体按 logsumexp 汇总为11色并居中。Qwen 测试0 缎带与牛鼻的单问首选分别红、黑。原问黑减红=12.880745−15.156162=−2.275417，反指转送=14.561203−12.370632=2.190571。S 正负步分差−2.176821和−2.360720，斜率=(−2.176821+2.360720)/.20=0.919495。Point to 同指向的原问−3.146715，转送后−2.372075，斜率0.405836。两问实际首选均红，完整转送只使前一句改答黑。示例图 case.png。

对十一色向量取 d=反指转送−原样，J=(S正−S负)/.2，u=d/‖d‖，a=〈J,d〉/‖d‖²，b=〈J,u〉，r=J−ad。实例0 的 a=12.73704/61.62545=0.20668，‖r‖=0.621；实例2 的 a=1.48874/2.32635=0.63995。后者的分母更小。hs14 预测两题 a 为0.1785、0.1761。另报正则化 g=〈J,d〉/(1+‖d‖²)。预测 u 单位化，重组用预测 a×预测 d 的范数×预测 u，加上预测 r 在预测 u 正交补的投影。直接预测 J 单独计。精确分解本身不计预测。

四格按接收状态为行、写入来源为列，A=Think about、B=Point to。相同剂量、两问再配平后的黑红斜率 [AA,AB,BA,BB]=[.5936,.5700,.4219,.4058]。按四项符号 ++++、++−−、+−+−、+−−+ 分别求和除4，得到共同、接收、写入、交互项。三模型统计以全部十一色和256个四格的平方和为分母，共同项扣除后另报三个变化分量。百分比不代表模型容量、参数占比或知识正确率。

### 结果及意义""")
    add('**双向行为校准与四格。** 下表为两方向有效行数、净命中及四格共同平方和占比。方括号均为组重抽区间。')
    three(['方向1 n','净命中','方向2 n','净命中','共同 %'],lambda k:sum(([stats[k]['gate'][key]['n'],ci0(stats[k]['gate'][key]['net'])] for key in ['first','other']),[])+[pct(stats[k]['cross']['total']['common'])])
    three(['接收 %','写入 %','交互 %','接收减写入 pp','变化平方和'],lambda k:[pct(stats[k]['cross']['varying'][q]) for q in ['receiver','input','joint']]+[pct(stats[k]['cross']['gap']),num(stats[k]['cross']['den'])])
    three(['配平写入余弦','同写入换接收','同接收换写入','两问原幅 J','两问 d','单位响应后占比差 pp'],lambda k:[ci0(stats[k]['cross'][q])for q in ['inputCos','fixedWriter','fixedReceiver','J','d']]+[pct(diag[k]['unit']['gap'])])
    add('**提前预测。** R 以百分数表示。hs14 相对两个基线的差报告百分点，hs8、hs14 同时过门不代表两层有显著差异。方向模板先单位化，分母采用训练单位方向的未归一均值。严格六位置原核另列。')
    for k,name in zip(MODELS,names):
        add('**'+name+'**')
        rows=[]
        for key in ['u','a','r','J','rebuild','d','b','g','robust','J_group','J_shared','J_delta','d_shared','d_delta']:
            obj=stats[k]['pred'][key];g=obj['gains']
            rows.append([key]+[pt(obj['R'][m])for m in ['frame','h0','h8','h14']]+[pct(g['h14'][m])for m in ['frame','h0']]+[yn(g[m]['pass'])for m in ['h8','h14']])
        table(['目标','模板','嵌入','hs8','hs14','14−模板','14−嵌入','8判定','14判定'],rows)
    add('rebuild 为 a 重组，robust 用 b 直接乘单位方向。group 为同物双向统一符号后16题平均，shared 和 delta 分别为相同布局的两问平均与半差。以下为方向分解诊断，低端占比取 d 长度最小的51行占全部 a² 总量的比例。')
    three(['最短 d','中位 d','低端 a² %','r 能量 %','J 与 d 余弦'],lambda k:[num(stats[k]['pred']['diagnostic'][v])for v in ['minD','medianD']]+[num(100*stats[k]['pred']['diagnostic']['lowA']),pct(stats[k]['pred']['diagnostic']['orthShare']),ci0(stats[k]['pred']['diagnostic']['parallel'])])
    add('**物体差异与匹配规则。** 同一物名对留下一个布局，与其他三个布局定向均值作比较。错物为同格其余15组的均值。另在每个布局相同的16组内中心化，随机重排整组物体4000次。单侧 P 针对残差余弦。此项用已测 J 作事后参照，不用于训练。')
    three(['与训练重叠0/1/2词片的物名数','同物 J','错物 J','hs14 残差余弦','置换 P','残差 R %'],lambda k:['/'.join(map(str,identity[k]['overlap']))]+[ci0(identity[k]['stable']['J'][v])for v in ['same','wrong']]+[num(identity[k]['permutation']['J']['h14'][v])for v in ['cos','p']]+[num(100*identity[k]['permutation']['J']['h14']['centeredR'])])
    add('**补充消融。** Qwen 双物开封后、GLM 和 Llama 启动前追加。保持题目和训练目标一致，去定向移除显式词元匹配方向积，仍有两个指向和物名对齐槽。下表为 hs14 对 J 的 R（%）。')
    three(['完整','去定向','仅定向物名','仅剩余核','严格六处','P4705 同题原核','完整减去定向 pp'],lambda k:[pt(diag[k]['compare']['14'][q]['J'])for q in ['full','unoriented','names','rest','sixOnly','oldSix']]+[pct(diag[k]['compare']['14']['unoriented']['gap_J'])])
    add('**误差来源。** 依次将 a 固定成训练均值、使用预测 a、加入预测正交剩余。后三列每次多给一个测试真值，仅作上限诊断。给真实 r 时保留原始 r，不再对估计方向正交化。')
    three(['常数 a','预测 ad','重组','重组−直接 pp','已知 d','已知 a','已知 r'],lambda k:[pt(diag[k]['oracle'][q])for q in ['const','ad','full']]+[pct(diag[k]['oracle']['full-direct'])]+[pt(diag[k]['oracle'][q])for q in ['oracle_d','oracle_a','oracle_r']])
    add('**补充读出。** Qwen、GLM 双物结果可见后加入，Llama 开始前冻结代码。只用问题中六处的归一状态学习是否指向先提及物。训练集为 P4705 前32组，训练标签由原词匹配生成。测试不读标签词元本身或物名槽。岭系数.05，成对时用原指向减反指状态。准确率平局计半，机会50%。另作单题线性分类，跨类型只取一个标签族256条训练、另一族256条测试。用 P4704 后32组旧 Look at 试题检查反向标签归属。仅对旧题的布局对照沿用 P4704 历史六处核。')
    selector=get('selector');transfer=get('transfer')
    table(['模型','层','成对 %','反归属成对 %','单题 %','单题左右→大小 %','单题大小→左右 %','反归属单题 %'],[[name,l]+[pct(transfer[k][l][a][q])for a,q in [('pairedNone','new'),('pairedNone','old_rev'),('singleNone','new'),('single0','new'),('single1','new'),('singleNone','old_rev')]]for k,name in zip(MODELS,names)for l in ['0','8','14']])
    add('将成对读出的第一或第二提及位置换算为已知物名槽次序，用定向物名核预测 J。去掉模板均值，仍保留物名边界和双向题。仅测试时取消显式标签匹配。三个版本均为相对训练均值的减误百分比。')
    table(['模型','层','学习符号','已知符号','无定向','学习减无定向 pp','诊断判定'],[[name,l]+[pct(selector[k][l][a])for a in ['learned','exact','constant','delta']]+[yn(selector[k][l]['pass'])] for k,name in zip(MODELS,names)for l in ['0','8','14']])
    single=get('one')
    add('**单题串联诊断。** 进一步只用当前问法六处状态预测提及顺序，再按已知的物名位置给两物核定向。无测试反指输入、无模板项、无测试指向匹配规则。训练端仍用指向标签，目标仍为双题定义的响应。hs0 只有固定问题六词，读出平局使无截距方向项为零。事后方法，不能据此认定在真实模型中找到了因果中介。')
    three(['单题 hs0 R %','单题 hs8 R %','单题 hs14 R %','14 减无定向 pp','14 减已知定向 pp'],lambda k:[pct(single[k][q]['R'])for q in ['0','8','14']]+[pct(single[k]['14'][q])for q in ['gap','exactGap']])
    add('**三物指向。** 行为只取三物单问首选非全同的题。本物命中率减其余两物平均命中率为净命中，错配是同一题强行改判为下一物。无匹配以伪映射计分。另在每种条件全部288行上，C 为正逆 V 作用差与正逆自然六处转送差的平均内积，另报两向量整体余弦。C 不跨模型比较绝对值。')
    for i,title in enumerate(['大小','温度','情绪']):
        add('**'+title+'**')
        rows=[]
        for k,name in zip(MODELS,names):
            for key,label in zip(modes,['原词','近义','字母','无匹配']):
                x=stats[k]['tri'][i][key]
                rows.append([name,label,x['n'],pct(x['behavior']),pt(x['wrong']),ci0(x['C']),ci0(x['cosine']),yn(x['passed'])if key!='null' else '对照'])
        table(['模型','条件','有效行','净命中 pp','错配 pp','C','整体余弦','判定'],rows)
        three(families[i][1].split(),lambda k:[pct(u)for u in stats[k]['tri'][i]['near']['words']])
    add((R/'interpretation.md').read_text('utf8').strip())
    add('### 运行与复核')
    add('补充诊断依次运行 tests/gpt5/p4706_selector.py、p4706_transfer.py、p4706_one.py。p4706_check_extra.py 用半维成对方程重算指向并核验每条输出与题面。selector.png 对比单题和成对读取。补充结果文件为各模型的 *_selector、*_transfer、*_one。日志百分比是按层折算的进度估计，Llama 的 forecast_locked 固定显示10%，紧接 B13 的12%，以时间戳及实际块号为准。')
    add('HEAD 4cf790797bfc30ef4e8554fbc570b4892d730df6，工作区已有其他改动，脚本与本轮证据哈希见 final.json。复核 P4705 完整清单与 P4697 三套模型文件。本地 RTX 5080 串行，逐层读取，未合并模型样本。运行前检查 D 盘，按批检查，进度见各模型 progress.log。')
    for k in MODELS:
        log=(R/k[0]/'progress.log').read_text('utf8').splitlines()
        add(k+' '+next(s[:19]for s in log if 'forecast_locked'in s)+' 封存预测，'+log[-1]+'。复算 '+str(audit[k]['count'])+' 项，核对误差最大 '+str(max(audit[k]['errors'].values()))+'，模型回放最大 '+str(audit[k]['replay'])+'。')
    add("""本地 .venv 离线执行 python tests/gpt5/p4706_panel.py，清单封存后 python -u tests/gpt5/p4706_run.py（内调 p4706_predict.py）。原目录禁止重复运行。每模型在落盘测试分数后执行 p4706_score.py、p4706_identity.py、p4706_diagnostic.py、p4706_cases.py。Qwen 第一遍评分早于单问落盘，待产物完整后复算。p4706_audit.py 用55个分差、独立带截距线性方程、四格均值与行列分量复核。首版核验漏了 G、G² 的独立归一化，Qwen hs0 最大差.007398，补齐复算公式后通过，未改预报、端点、判据。p4706_charts.py 和 p4706_report.py 出图、汇总。没有独立节点复现。

结果目录 tests/gpt5/result/p4706。protocol.md 与封存时间、逐题 *_cases.jsonl、*_stats.json、*_identity.json、*_diag.json、audit.json 和 final.json 配套。q、g、l 各自保留 g0/g8/g14 的训练对全组核、pred、test、cal 和 tri0–2，未存全部隐藏态，需原入口复跑才能重建高维方向。保留核用于后续复用，仅清本轮临时绘图字体缓存。报告图 case、forward、share、cross、rule、behavior、cosine。""")
    (R/'README.md').write_text('\n\n'.join(b)+'\n',encoding='utf8')
    write(R/'conclusion.json',dict(phase=4706,status='local_recalculated',summary=(R/'interpretation.md').read_text('utf8'),models=stats))
if __name__=='__main__':report()
