from p4752_panel import *
import json
def build():
    rows=read(R/'rows.json')
    atlas=['# P4752 · 语义关系与功能图谱','',
           '按下表进入各模型。编号从零开始。末位的路由为观察量，末位倒数第四层的整组消融另有因果对照。','',
           '[报告](README.md) · [跨层类别关系](relations.md) · [指标及分层表](tables.md) · [输入与划分](rows.json) · [锁定协议](protocol.md) · [来源对照](links.json)','',
           '|模型|32 类相对关系|读物名的逐头变化|原生头与单元|逐题记录|','|---|---|---|---|---|']
    for k in MODELS:
        atlas.append(f'|{k}|[四阶段]({k}/classes.png)|[四属性]({k}/routes.png)|[索引]({k}_edges.csv)|[读出]({k}_cases.jsonl)|')
    atlas+=['','![状态](paths.png)','![因果](groups.png)','',
            '## 类别与物名','每词占八行，前四行是第一套问法，后四行为第二套。属性依次为颜色、形状、质地、类别。工作分类未要求互斥，例如服装与鞋类相关，地质材料一栏混合自然矿物与常见宝石。','',
            '|编号段|工作分类|发现词|留出词|','|---|---|---|---|']
    for i in range(0,4096,128):
        q=[r['name']for r in rows[i:i+128:8]]
        atlas.append(f"|{i}–{i+127}|{rows[i]['cl']}|"+', '.join(q[:8])+'|'+', '.join(q[8:])+'|')
    atlas+=['','## 一词两义及关联对照','每词两套提示，各按词在前、提示在前排列。下表记录第二套提示位于词之前时，两项候选的首词竞争结果。✓ 表示两义都偏向预期候选，1 表示仅一义，0 表示两义均未命中。提示可能单独决定答案。','',
            '|起始行|目标词|划分|两个提示 → 关联词|另一组|Qwen|GLM|Llama|','|---|---|---|---|---|---:|---:|---:|']
    wins={}
    for k in MODELS:
        with (R/(k+'_cases.jsonl')).open(encoding='utf8')as f:
            wins[k]=[int(x.get('winner',[None])[0]==x['expected']) for x in map(json.loads,f)]
    for i in range(4096,4608,8):
        x=rows[i]
        def cue(w):
            a,b=w['Rchar'];return w['text'][a:b]
        cues=[f"{cue(rows[i+j])}, {cue(rows[i+4+j])} → {x['candidates'][j]}"for j in range(2)]
        atlas.append(f"|{i}|{x['name']}|{x['split']}|"+'|'.join(cues+['01✓'[sum(v[i+6:i+8])]for v in wins.values()])+'|')
    atlas+=['','## 原始矩阵检索','',
    '- 每模型目录以行号关联。h{深度}.npy 为 [3,5553,宽度]，顺序为名称均值、属性或提示均值、末位。z{层}.npy 为 [5553,MLP宽度]，读取 down_proj 输入。units.npz 的 ids 是五组原生编号，active 为活跃比较组。',
    '- route.npy 为 [层,行,查询头,8]。最后一轴依次为物名、问题片与自身的注意力质量，物名、问题片及全头的内容写入范数，物名与问题片的写入分别与全头写入的内积。均在 O 投影前。profiles.npz 的 routes 按层、工作类、问题、头、指标排列。',
    '- geometry.npz 存各状态与32类中心的关系。模型名加 _geometry.json 为全层读出，_transfer.json 为等长无共同片对照和四问混淆，_native.json 为属性方向符号复现数，_scores.json 包含分组输出。_edges.csv 的前两类边分别按门控乘积差和读物名权重差计，量纲不同。多义单元按幅度选，无固定正负角色。',
    '- output.npz 按干预、行、词表候选排序，词元见同名模型 JSON。tokens 和 values 保留全词表前两名，kl 为原分布到指定干预的全词表散度。多义和植物题 Gold 由 choices 对应的 candidates 及 target 定位。4608–4735 为历史日常物，4736–5552 为植物对照。',
    '- 复算示例可在仓库根目录以 NumPy 的 mmap_mode="r" 打开 tests/gpt5/result/p4752/qwen/route.npy，索引 [29,4527,32] 得到 B29/H32 对 click 与 mouse 的八项读数。']
    (R/'atlas.md').write_text('\n'.join(atlas)+'\n','utf8')
if __name__=='__main__':build()
