"""Describe the frozen comparisons, native answers and range of the new evidence."""
from collections import Counter
from full_request_shift import D, read, save, lines

def run():
    con=read(D/'conclusion.json');v=read(D/'validation.json');rows=[q for q in lines(D/'case_results.jsonl') if not q['anchor']]
    by={(r['noun'],r['arm']):r for r in rows};names=sorted({r['noun'] for r in rows})
    summary=[]
    for n in names:
        w,c=by[n,'word'],by[n,'color'];m=c['models']
        summary.append(dict(noun=n,open=w['output'],answer=c['output'],target=c['expected'],prediction=m['shift']['text'],
              exact=m['shift']['exact'],prior_gain=m['constant']['kl']-m['shift']['kl'],kl=m['shift']['kl'],prior_kl=m['constant']['kl'],
              word_case=w['case_id'],color_case=c['case_id']))
    save(D/'colour-summary.json',summary)
    tab=[]
    for f,label in [('shift','原物名加统一偏移'),('unshifted','直接用原物名的关联词分布'),('constant','所有物名共用发现集问色平均分布'),('wrong','错配同类物名加同一偏移')]:
        t=con['models'][f];tab.append(f"|{label}|{t['kl']:.3f}|[{t['ci'][0]:.3f}, {t['ci'][1]:.3f}]|{t['exact']}/42|")
    gains=[]
    for f,label in [('unshifted','原关联词'),('constant','共同问色分布'),('wrong','同类错名')]:
        g=con['gains'][f];gains.append(f"|{label}|{g['mean']:+.3f}|[{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]|{g['positive']}/21|{'通过' if g['passed'] else '未过'}|")
    best=sorted(summary,key=lambda r:r['kl'])
    show=[next(r for r in summary if r['noun']==n) for n in ('pea','wedding dress','skull','clock','honey','scissors','muffin','canoe')]
    case_rows=[f"|{r['noun']}|{r['open']}|{r['prediction']}|{r['answer']}|{r['target']}|{r['kl']:.3f}|" for r in show]
    seal=read(D/'forecast-seal.json');op=read(D/'color'/'opened.json');res=con['models']
    report=f"""### 同一个请求偏移能解释哪些物品的问色回答

42 个未参与拟合的物名中，把物名的关联词分布加上统一的问色偏移，猜中 17 个实际首 token。直接沿用关联词首选为 0 个；只按训练家族的共同问色分布一律猜同一词为 14 个；把物名换成配对的同类物品为 6 个。若评价完整的 151,936 个下一词概率，统一偏移的平均误差为 2.664 nat，共同问色分布为 2.346 nat。与共同分布的差异区间跨零。因此冻结的三项比较通过两项，统一偏移的整体预测门和绝对保真门均未通过。

#### 怎样封存预测

复用本地 Qwen3-14B BF16 上一轮 53 个发现家族的问关联词和问色原场。固定同一英语提示，把 “Give one word associated with the named object.” 中的 word 改为 color，其他字符、实际分词长度、答前位置相同，唯一变化是请求 token 3409 与 1894。无答案示例、档案、选项或图片。使用上一轮已定义的 21 对、42 个历史物名，逐对核对同名词大类、同答前绝对位置及相同末 token。新题 56–58 个 token。物名在以前的其他问法曾曝光，两个请求的新输入在所核的父档中均无完整命中。两问法各有两个已有发现题哨兵，用于校准。

令 z 为答前原生词表 logits。每行先减去自己的全词表均值。用 53 个发现家族的“问色 z 减问关联词 z”取平均，得到一个所有物名共用的 151,936 维偏移 d。物名 i 的预测为 softmax(z关联词,i + d)。共同问色基线取训练家族问色**概率**的算术平均；在训练集的平均正向 KL 目标下，它是最优的共同分布。另比较同物关联词本身、错配物名加完全相同的 d。拟合偏移和基线均未用 42 个测试物名的输出。

本机单 GPU，8×80 原生 BF16 布局，逐步贪心生成至 EOS 或 16 个 token，两个请求依次采集。先取得关联词一臂，封存 42 个完整预测及各自摘要，然后才启动另一臂的真实问色采集。预测在 {seal['utc']}（UTC）封存，问色臂在 {op['utc']}（UTC）打开；预测 SHA-256 为 {seal['sha256']}。四道哨兵的完整首步词表及生成序列均与父档逐位一致。

#### 冻结的比较

使用 KL(问色实测分布 || 预测分布)，单位为 nat，越小越好。两个物名先在对应物对内取平均，21 对等权，按物对重抽 30,000 次。成功门要求同时胜过三个基线，且每项平均改善至少 0.10 nat、经三项校正的区间下界为正。另预注册较严格的绝对准确门，要求相对门通过、平均 KL 的 95% 上界不超过 0.50 nat 且首 token 命中率至少 75%。

|预测方法|平均 KL|平均 KL 的 95% 区间|命中实际首 token|
|---|---:|---:|---:|
{chr(10).join(tab)}

|与统一偏移比较的基线|基线 KL 减统一偏移 KL|三项同时区间|物对方向为正|判定|
|---|---:|---:|---:|---|
{chr(10).join(gains)}

同物加偏移平均比同类错名少损失 3.574 nat，20/21 对为正。它能利用原物名的一部分词汇信息。相对共同问色分布，均值为 −0.318 nat，原物名方法只在 9/21 对物品的平均 KL 更低。整体误差与猜中第一名反映不同性质，某些物名的首选虽对，另一些的实际答词却几乎没有分到概率。概率集中程度是下一项可检验解释。

#### 保留的正确例和反例

|物名|模型自由答关联词|偏移预测的首 token|模型问色完整回答|人类典型色参照|统一偏移 KL|
|---|---|---|---|---|---:|
{chr(10).join(case_rows)}

多数错误可回查具体词。clock 的关联词是 time，加偏移后仍选 time，模型问色答 black，人类参照白。skull 的关联词是 bone，偏移仍报 bone，模型问色答 white。honey 的预测首 token 是 be，问色实际完整答 amber。be 与 bl 等片段只代表下一步，预测器未被用来自回归生成整段文本。人类参照只给评估端。42 道问色全部自然结束、全部为单个小写词；39 道基本色、34 道与人类典型色按原规则一致。42 道关联词全到 EOS，其中 41 道单个小写词，40 道为冻结颜色词表外的单词；butter 原答 butter knife。没有按回答好坏删题。

#### 验证和适用范围

独立复算 53 族拟合、{v['sealed_coordinates']:,} 个封存预测坐标、{v['native_logits']:,} 个原生词表值、{v['score_checks']} 组全词表 KL 和 3 个配对区间。数值最大误差 {v['error']:.2g}。回放可按词表 ID 切换任意实际 token，显示这道题的原始 logit、原物/错物预测、模型实答对数概率、B20 和 B39 在四个题面位置的 5,120 维残差；同量纲切换保持坐标范围。反例和校准题均可检索，校准题的留出预测显示为无。

本轮测得同一物名还有可用于预报的一部分信息，但没有把它定位在某个 Head、MLP 或参数内，更没有证明模型知道一个具体实物的真实颜色。先在训练侧逐家族留一，估计是否用一个固定比例将原物偏移分布与共同问色分布混合可以纠正过度集中的预测；终点仍需同时超过两个端点和同类错名。对本批旧物名的复算只算方法诊断；24 对独立近类异色物品的真实身份门照旧。

[逐题问答、全词表和残差 3D 回放](物品原值-3D.html) · [原始回答、判定与反例](case_results.jsonl)
"""
    (D/'研究结果.md').write_text(report,'utf8');print('Wrote 42 family summaries and full report.',flush=True)

if __name__=='__main__':run()
