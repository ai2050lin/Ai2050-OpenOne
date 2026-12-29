from p4732_panel import *
data=[read(R/f'{tag}_report.json') for tag in MODELS]
txt=['### 预先指定的四项比较','', '各项是同题十一色中心化分数向量的平方误差差值，正数有利于候选。方括号为47个物体成组重抽一万次、12项同时比较的逐项99.5833%区间。','', '| 指标 | Qwen | GLM | Llama |','|---|---:|---:|---:|']
def row(name,vals):
    txt.append('| '+' | '.join([name,*vals])+' |')
for k,name in zip(('off','only','forecast','route'),('同幅切断群 − 同幅切断活跃','仅留活跃 − 仅留群','均值 − hs14 预测','双遮后补活跃 − 补真群')):
    row(name,[f'{p:.3f} [{l:.3f}, {h:.3f}]'for p,l,h in [r['primary'][k]for r in data]])
txt+=['','### 新物新问法的全部分支','','每格依次是平均平方误差、十一色参考命中、全词表首词与自然不同的题数、自然到干预全词表平均 KL。分母188。','', '| 分支 | Qwen | GLM | Llama |','|---|---:|---:|---:|']
for k in read(R/'qwen/arms.json'):
    row(k,[f"{v['err']:.4f} / {v['correct']} / {v['flip']} / {v['kl']:.5f}"for v in [r['new'][k]for r in data]])
txt+=['','### 预测与基线','','相对训练均值回填的十一色误差降低百分数。仅替换目标层末位选中群。负数表示退步。','', '| 切分与输入 | Qwen | GLM | Llama |','|---|---:|---:|---:|']
for sub in ['new','old','flower']:
    for k in ['h0','h8','h14','product']:
        row(sub+' '+k,[f"{r[sub]['vsmean'][k]:+.2f}"for r in data])
txt+=['','### 解释分支名','','off 数字是关掉排名前若干单元。anchor 为本模型单元。active、random 为活跃或随机32个。cut 和 ctrl 依次为配平后候选与对照，pc 是训练乘积残差主成分。zero 清空该块末位 MLP 写入，only 和 onlyActive 从清空状态仅加回对应群。fill 用预测或均值填关群空位，product 将预测的两支相乘，true 还原原值。G、U、GU 为同物内外部位互换激活后的门、上投影或两者。partV 是仅置部位 V 为零，part、name、both 是屏蔽对应直读，background 是背景，early、late 是早晚两段分别遮部位。后缀 True 或 Active 是覆写该群为自然值，mean、h14 是用训练均值或预测值覆写，Off 是关闭该群。']
(R/'tables.md').write_text('\n'.join(txt)+'\n','utf8')
