from p4705_panel import *
import json
def fmt(x):return f'{x:.4f}'
def ci(x):return f'{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]'
def pt(x):return f'{100*x[0]:.2f}'
def yn(x):return '通过'if x else '未过'
def report():
    b=[];add=b.append
    names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
    def table(header,func):
        rows=['| 模型 | '+' | '.join(header)+' |','|---|'+'---|'*len(header)]
        for k,title in zip(MODELS,names):rows.append('| '+title+' | '+' | '.join(map(str,func(k)))+' |')
        add('\n'.join(rows))
    def pull(key):return {k:read(R/f'{k}_{key}.json')for k in MODELS}
    stats=pull('stats');aux=pull('detail');cond=pull('cond')
    B={k:v['binary']for k,v in stats.items()}
    C={k:v['cycle']for k,v in stats.items()}
    pr={k:v['pred']for k,v in stats.items()}
    add("""### 测试目标

P4704 中，重建六处 V 更准的处理在颜色端更差。P4705 检验把输入增量配平后，物名匹配 S 相对背景内容 U 的优势是否仍在，能否在得到干预端点前用 hs[8]、hs[14] 预报十一色方向和换指增益。在三物体问题检验键值重排的代数对称是否足以解释选择结果。用户指定本地离线跳过中心。未改权重、客户端或 3D 图谱。

### 测试输入文本

双物模板由 The {标签} object is the {物名}. 两句和说明句组成，说明句在开头或两物之后。末句 {Focus on / Look at} the {指向} object. What color is it? The answer:。沿用 P4704 物体组与原分词，前32组 Focus on 用于训练，后32组 Look at 用于留出。四个二值因素（左右或大小、说明句位置、提及顺序、标签分配）保留奇数个1的8格×两个指向。低阶因素配平，存在高阶混叠。每模型训练与测试各512行。全名互斥，词片可重复，旧物旧题上的新干预。

P4705 测试索引183（P4704 测试367）的实际输入和反指对照

`The left object is the plum slice. The right object is the iron spoon. This is a description of two objects. Look at the right object. What color is it? The answer:`

`The left object is the plum slice. The right object is the iron spoon. This is a description of two objects. Look at the left object. What color is it? The answer:`

三物模板把说明句替换为第三个同构物名句，三物在同一组内位置固定，标签归属循环轮转，三个指向都问。每模型32组×4种提示×3种分配×3个指向=1152行。原词、近义、字母、无匹配每种288行。

`The small object is the iron spoon. The medium object is the apple sauce. The large object is the plum slice. Look at the small object. What color is it? The answer:`

`The small object is the iron spoon. The medium object is the apple sauce. The large object is the plum slice. Look at the tiny object. What color is it? The answer:`

大小标签 small/medium/large 对应近义提示 tiny/average/big，字母条件把前文和指向同时改成 A/B/C。无匹配保留前文大小只问 X/Y/Z，伪对应无真实答案。单问颜色取 P4702 的 Here is the iron spoon. What color is it? The answer: 等原分数，代表模型首选，不保证是真实物色。

### 修改方案

原生零基，Qwen3-14B 与 GLM-4-9B-Chat-HF B0–39，Llama-3.1-8B 基础版 B0–31。例中 Qwen 的物名5–6、13–14，三物再有21–22，指向27，六处28–33为 object . What color is it，末四34–37。GLM 整体+2，Llama +1。全头，在每块固定六处注意力的自然来源，S 仅改物名分数，U 仅改非物名组内加权内容，保留非物名 logsumexp 和未指定原值。重新计算六处残差、MLP 和下层 V。末四从同一原 hs[14] 起算，仅替换六处 V，其余前缀缓存不动，末四自身逐层重算。范围内的受控接收效应，不代表自然前向全部通路。

双物每层在六位置×原生 KV 头×头维度上取 S、U 两个 V 变化范数的较小值 m，方向各自单位化再乘 m。同格下一组的 S 记 W，两个独立高斯方向记 R/T，三者也配到 m。对原 V 加 ±0.10，S/U 另测 ±0.25。干预覆盖 B14 到末层，得到多层联合方向导数近似。三物在六处把每段两片 K 或 V 从槽 i+1 循环搬到 i，另测反向 V。旋转前 K 保留目标位置，旋转后 K 连同位置相位一起移动。所有末四接收状态均按同一规则重算。

### 对照与判定标准

见 protocol.md、seal.json。技术回放容差 .005。双物单问首选有别时两个指向各自净优势下限须正。S 投影及相对 U、W、随机均值之差下限均正为通过。提前预测用 P4704 已保存的11位置分组余弦 Gram，G 加逐元平方及六处指向差线性核，岭 .05，按格训练均值加核残差。原始核另列。仅输入原问题与指定反指的可见前缀状态，按模型在测试组新干预之前封存。需相对训练均值 R>0 且优于模板与同法 hs0 的差下限均正。三物净命中和正逆内积均下限正并胜无匹配，才支持指向。测试组按32组重抽4000次给95%区间，约能检0.51个配对标准差。多项未校正，三模型共用材料，属于受控机制探索。

### 计算过程

48个词元变体以 logsumexp 聚合为11色，逐行居中。铁勺例 Qwen B26 的 S/U 原增量范数23.91888/27.60238，各调为23.91888，实际 ±0.10 的增量范数均为2.39189。红减黑原值14.26572−17.09207=−2.82635，完整反指六处转送为16.34933−11.50287=4.84646。S 正步14.30826−16.96585=−2.65759，负步14.23195−17.20599=−2.97404。故斜率约 (−2.65759+2.97404)/0.20=1.5822。U 斜率约 (−2.80618+2.84478)/0.20=0.1930。模板、hs8、hs14 对 S 的红黑斜率预测为+0.2067、−0.2398、+0.8329。原首选黑未因小步而改变。图见 case.png。

十一色向量 J=(y正−y负)/(2h)，d 为接收完整反指六处 V 的变化，P=Σ〈J,d〉/Σ‖d‖²，g=〈J,d〉/(1+‖d‖²) 是逐题正则化增益。P 可以拆成响应长度比乘整体余弦。例中 g=0.1543，hs8/hs14 预报0.1642/0.0898。P 为局部响应投影，不是正确率或整段复现率。

### 结果及意义
""")
    def gate(k):
        s=B[k];g=s['gates'];return [ci(g['experimental']['net']),ci(g['reference']['net']),fmt(s['den']),str(s['parts']['S']['positive'])+'/512',yn(s['passed'])]
    table(['实验物净优势','参照物净优势','P 分母','S 正投影','等幅主检'],gate)
    table(['S','U','W','随机一','随机二'],lambda k:[ci(B[k]['parts'][m]['projection'])for m in 'SUWRT'])
    table(['S−U','S−W','S−随机','S 剂量 .25','U 剂量 .25'],lambda k:[ci(x)for x in B[k]['diff'].values()]+[ci(B[k]['parts'][m]['large'])for m in 'SU'])
    table(['S 长度比','U 长度比','W 长度比','S 余弦','U 余弦','W 余弦'],lambda k:[fmt(B[k]['parts'][m][t][0])for t in ['rms','cosine']for m in 'SUW'])
    add('**提前预测。** R=1−Σ预测误差平方/Σ相对训练均值误差平方，表内为百分数。能量是事后看过 S/U 自身范数的线性回归参照。')
    for metric,title in [('S','有符号十一色响应 J_S'),('gS','逐题换指增益 g_S')]:
        add('**'+title+'**')
        table(['模板','hs0','hs8','hs14','实测能量','8通过','14通过'],lambda k:[pt(pr[k][metric]['scores'][j])for j in ['frame','h0','h8','h14','energy']]+[yn(pr[k][metric]['gains'][j]['passed'])for j in ['h8','h14']])
    add('**附加误差诊断。** Qwen 双物开封后、GLM 和 Llama 启动前冻结 conditional.md。训练标量 a=Σ〈J_S,d〉/Σ‖d‖²。给真实 d 时用 a×d 估计 J_S。同物其它格使用其余7对已测 J_S 统一指向后求平均。单问对照用训练拟合的单标量乘测试物体的单问色差。最佳投影还使用本题 J_S。下表是事后对照，均不计早层预测。')
    table(['训练 a','已知 d','单问','其它格','最佳投影','原格 S 复制'],lambda k:[fmt(cond[k]['a'])]+[pt(cond[k]['estimate'][j])for j in ['known','single','other','optimal']]+[pt(pr[k]['S']['scores']['copyOld'])])
    add('**三物循环。** 沿原顺序正向与逆向替换 V，效应差 u=y正−y逆，对照 t=自然指向下一物与前一物的六处 V 转送差。C=Σ〈u,t〉/288。净命中为三物单问首选非全同条件下，本物命中率减另外两物的平均命中率。无匹配按假定映射打分。')
    for mode,name in zip(['literal','meaning','letter','null'],['原词','近义','字母','无匹配']):
        add('**'+name+'**')
        table(['行为行数','净命中','C','整体余弦','指向主检'],lambda k:[C[k][mode]['n']]+[ci(C[k][mode][j])for j in ['behavior','C','cosine']]+[yn(C[k][mode]['passed'])if mode!='null'else '对照'])
    add('**原词条件的排列误差。** 配套置换以相对原样的偏差范数除以单换正向 V 效应范数，单换 K 以相对逆 V 的偏差范数除以逆 V 效应范数。两者均先汇总平方再开根。')
    table(['旋转后配套','旋转后 K','保留位置配套','保留位置 K'],lambda k:[f"{C[k]['literal'][j][0]:.7f}"for j in ['postPair','postK','prePair','preK']])
    add('**错物对照稳健性。** W 从下一组取同格方向，原组重抽可能低估相邻依赖。事后 p4705_robust.py 另取偶数接收组与奇数接收组，各自构成16个内部不重叠的收供对子，分别重抽4000次，种子470501。两次分拆彼此不独立。')
    robust=pull('robust')
    table(['S−W 偶数组','S−W 奇数组','S−U 剂量 .25'],lambda k:[ci(robust[k][j])for j in ['0','1','largeSU']])
    add((R/'interpretation.md').read_text('utf8').strip())
    add("""### 运行与复核

HEAD 4cf790797bfc30ef4e8554fbc570b4892d730df6，含先前改动，脚本以 final.json 为准。读取核验 P4704 清单98项与 P4697 模型文件49项。按 seal.json 锁定三套实际输入、协议和代码。主指标另在 Qwen 测试分数产生前锁定 score 脚本。运行器依序执行训练组、提前预报、封存、测试组和三物组。每模型 plan.json、forecast.json、progress.log、audit.json、done.json 留有时间戳和哈希。NVIDIA GeForce RTX 5080，单模型租约，BF16 原权重按层转 FP32，SDPA 自然运行和末四，六处使用显式分组计算。组重抽与方向随机种子均为4705。""")
    for k in MODELS:
        f=R/k[0];logs=(f/'progress.log').read_text('utf8').splitlines()
        add(k+' '+next(x[:19] for x in logs if 'forecast_locked' in x)+' 已封存预测，'+logs[-1]+'，回放误差上限实测 '+str(max(read(f/'audit.json').values())))
    add("""在项目 .venv 和离线环境执行 python tests/gpt5/p4705_panel.py 编排，python -u tests/gpt5/p4705_run.py 运行，内调 p4705_predict.py。封存目录禁止覆盖。p4705_score.py、p4705_detail.py、p4705_conditional.py 汇总主检和补充诊断。python tests/gpt5/p4705_audit.py 复核分词与模型身份记录、生成顺序、逐题结果、55 分差和独立核解。python tests/gpt5/p4705_charts.py、p4705_table.py、p4705_report.py 出图与报告，node tests/gpt5/p4705_verify_table.cjs 检查离线表格控件与所有行数据，不含浏览器截图验收。仅本机复算，未作独立节点确认。

结果目录 tests/gpt5/result/p4705/。q、g、l 下 train/test 的 npz 存双物十一色分数组与 trace（B14 起 S、U、配平、转送四个范数，原方向内积与配平后两范数），three 存三物各条件，pred 存 J_S、J_U、gS、gU、d 顺次拼成的35个预测值。未保留全维激活，复核方向需按原脚本重生成。*_stats.json 存区间和对照，*_detail、*_cond 为分开锁定的补充，逐题见 case_results.jsonl 和各模型 *_cases.jsonl。inspect.html 可离线查看双物十一色。图为 case、gain、match、cycle、route、predict、conditional。正式结果与必要日志保留，仅清理本轮绘图字体缓存。""")
    (R/'README.md').write_text('\n\n'.join(b)+'\n',encoding='utf8')
    with (R/'case_results.jsonl').open('w',encoding='utf8')as w:
        for k in MODELS:
            for line in (R/f'{k}_cases.jsonl').read_text('utf8').splitlines():
                row=json.loads(line)
                keep=['track','model','id','prompt','winner']+(['gain','predicted_gain','goal']if row['track']=='test'else['C','condition'])
                w.write(json.dumps({j:row[j]for j in keep})+'\n')
    write(R/'conclusion.json',dict(phase=4705,scope='local_recalculated',audit=read(R/'audit.json'),models=stats,conditional=cond,interpretation=(R/'interpretation.md').read_text('utf8')))
if __name__=='__main__':report()
