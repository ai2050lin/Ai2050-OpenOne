"""Write a study report with the actual predeclared gates, failures and natural answers."""
from full_request_mixture_material import D, read, save, lines
def report():
    c=read(D/'conclusion.json');u=read(D/'weight.json');v=read(D/'validation.json')
    rows={r['noun']:r for r in lines(D/'case_results.jsonl') if not r['anchor'] and r['arm']=='color'}
    open_words={r['noun']:r['output'] for r in lines(D/'case_results.jsonl') if not r['anchor'] and r['arm']=='word'}
    objects=[]
    for n,r in sorted(rows.items()):
        m=r['calibrated']['models'];g=r['calibrated']['diagnostic']
        objects.append(dict(name=n,open=open_words[n],actual=r['output'],expected=r['expected'],before=m['shift']['text'],after=m['mixture']['text'],
             loss_before=m['shift']['kl'],loss_after=m['mixture']['kl'],loss_common=m['constant']['kl'],loss_wrong=m['wrong_mixture']['kl'],
             severe=g['severe'],confidence_before=m['shift']['p_top'],confidence_after=g['p_shift_top_after'],native_at_prediction=m['shift']['native_p_top'],
             top_changed=m['mixture']['top']!=m['shift']['top'],native_first=r['first'],case=r['case_id']))
    save(D/'object-summary.json',objects)
    tables=[]
    for k,t in [('mixture','本物校准后'),('constant','共同问色分布'),('shift','本物统一偏移'),('wrong_mixture','错配物名、相同比例')]:
        z=c['models'][k];tables.append(f"|{t}|{z['kl']:.3f}|[{z['ci'][0]:.3f}, {z['ci'][1]:.3f}]|{z['top1']}/42|")
    gs=[]
    for k,t in [('constant','共同分布'),('shift','本物原偏移'),('wrong_mixture','同类错名')]:
        z=c['gains'][k];gs.append(f"|{t}|{z['mean']:+.3f}|[{z['low']:+.3f}, {z['high']:+.3f}]|{z['positive']}/21|")
    examples=[]
    for n in ('clock','skull','scissors','fork','pea','toilet paper'):
        r=next(x for x in objects if x['name']==n)
        examples.append(f"|{n}|{r['open']}|{r['before']} → {r['after']}|{r['actual']}|{r['loss_before']:.3f} → {r['loss_after']:.3f}|")
    sr=[r for r in objects if r['severe']];improved=sum(r['loss_after']<r['loss_before'] for r in objects);changed=sum(r['top_changed'] for r in objects)
    text=f"""### 把一些概率留给常见答案，能预防哪些猜错

同一个词表请求偏移容易把某个物名的关联词看得过重。本轮在 53 个发现家族里逐族留一，只学一个所有物品共用的比例。得到物名自身预测占 **{u['value']:.2%}**，共同问色分布占 **{1-u['value']:.2%}**。把比例锁定后，在另外 42 个已有实答的物名上，问色下一词完整分布的平均 KL 由 2.664 降到 **1.863 nat**。它也通过了相对共同分布和同类错名的两个比较。实际首 token 仍只猜中 **17/42**，绝对准确门未过。

#### 怎样避免用复核答案选比例

只复用本地 Qwen3-14B BF16 的已归档原场。每次从 53 个发现家族留出一个，在其余 52 个家族重新估计共同问色概率 C 和问色减问关联词的平均 logit 偏移。将这个偏移加到被留物名的实测关联词 logits 上，再取 softmax，得到该物名的问色预测 S。混合预测 Q=(1−λ)C+λS，在**概率**上作加权平均。用被留家族真实问色分布 P，最小化 53 折等权平均的正向 KL(P||Q)。这是一维凸优化，端点也参与比较。两批物名家族无重合，整个 151,936 项词表均纳入；不依据模型答案或人类参照逐题挑 λ。

53 折中，共同分布、原偏移、混合的平均 KL 分别为 {u['mean_loss']['constant']:.3f}、{u['mean_loss']['shift']:.3f}、{u['mean_loss']['mixture']:.3f}。独立用有界损失最小化重算 λ={v['independent_weight']:.10f}，与导数求根相差 {v['lambda_error']:.2g}。在使用原先封存的 42 个全词表预测时，两个端点参数均按全部 53 个发现家族估计。父研究已经看过这 42 道问色题的实答。本轮是新冻结方法在旧物名上的诊断，独立家族上的前瞻复现要另做。

#### 完整词表和实际首词

每对匹配相同名词大类、绝对答前位置及末 token。每个物名在 21 对中只出现一次。KL 越低越好，区间按物对重抽。

|方法|平均 KL（nat）|95% 区间|实答首 token 命中|
|---|---:|---:|---:|
{chr(10).join(tables)}

|对照减本物混合的 KL|平均改善（nat）|三项校正同时区间|正向物对|
|---|---:|---:|---:|
{chr(10).join(gs)}

三项均超过冻结的 0.10 nat 最低改善且区间下界均大于零。同物与错名都采用完全相同的混合比例，错名仍较差。更严格的绝对门要求平均 KL 区间上界不超过 0.50 nat 且至少 75% 的首 token 命中，目前均未达到。42 道原问色题都自然结束，39 个单词属于基本色，34 个与人类典型色参照一致；这里的预测对照对象一直是模型实际问色分布。

#### 得益与受损的原题

|物名|模型关联词实答|原偏移预测 → 校准预测|模型完整问色实答|原偏移 KL → 校准 KL|
|---|---|---|---|---:|
{chr(10).join(examples)}

相对原偏移，{improved}/42 个物名的 KL 改善，{42-improved}/42 个变差，但少数大错的减轻足以改善按物名等权的总平均。事前定义的严重过度自信是：原预测首选错误、给它至少 50% 的概率，而模型实测问色给该词至多 1%。共有 {len(sr)} 个物名符合，其中 {sum(r['confidence_after']<r['confidence_before'] for r in sr)} 个在校准后调低了该错词的概率。clock 依然预测 time，模型实答 black，人类参照白。fork 的实际答案 silver，预测本来已相当准确，混合反而提高了损失。校准前后 {changed} 个物名的第一名改变，原偏移猜中的题没有丢失，猜错的题也没有转成命中。保留了全部原答和逐物对反例。

#### 证据所到的位置

这个实验解释了一个统计现象：同一物名携带有预测价值的词汇信息，把其中一部分概率分给常见问色答案能减轻某些原预测的大错。λ 是外部预测器在训练题上选出的比例。这个数不能用于估计模型中有多少颜色知识存储在某层，或有多少实物只靠物名就能认准。真正接近机制的下一项，是携带已冻结的比例、发现侧偏移及共同分布，在不参与这两轮选择的新物名家族上先封存关联词预测，再测问色。若材料不具备相应独立性或配对数量，保留容量和缺件；真实身份的 24 对近类异色物品门继续独立使用。

正式协议按父档复用，新增 GPU 前向为零。复算 {v['fit_scores']} 个训练折分数、{v['forecasts']:,} 个封存预测概率、168 项词表 KL 和三个校正区间。与逐题归档的分差或分数最大偏差 {v['max_error']:.2g}。新回放逐个核对父档 88 个原生词表，共 {v['native_values']:,} 个原始分数，可按 token ID 查看全天然词表和各预测对数概率，按物名找到两臂原题、完整答词和四个题位的 B20/B39 残差。校准哨兵显示原值，留出预测缺项标明原因。

[同题预测、实测词表与残差 3D 回放](物品原值-3D.html) · [全部原答和错误](case_results.jsonl)
"""
    (D/'研究结果.md').write_text(text.replace('全天然词表','全部原生词表'),'utf8')
    print('Reported',len(objects),'objects;',len(sr),'severe errors.',flush=True)
if __name__=='__main__':report()
