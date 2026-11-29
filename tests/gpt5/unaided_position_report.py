"""Expose the registered discovery result with source question and native 3D linked by ID."""
from pathlib import Path
import json
import shutil
from unaided_position_transfer import OUT,PARENT,read,save,file_sha
from unaided_request_pilot import lines
from fresh_identity_view import PAGE

NATIVE='原运行四位置原值.html'

def build():
    s=read(OUT/'conclusion.json');cases=lines(OUT/'case_results.jsonl')
    checks=read(PARENT/'view-check.json');h=read(OUT/'history.json')['receipts'][s['parent']]['hashes']
    assert h[PAGE]==file_sha(PARENT/PAGE) and h['view-check.json']==file_sha(PARENT/'view-check.json')
    shutil.copyfile(PARENT/PAGE,OUT/NATIVE)
    classes=s['classes'];rows=[]
    for r in cases:
        forecasts=[]
        for pos in range(4):
            scores=r['scores'][f'after39/{pos}'];forecasts.append(classes[scores.index(max(scores))])
        rows.append({k:r[k] for k in ('case_id','noun','frame','attribute','prompt','reference','raw','eos')}|dict(forecasts=forecasts))
    byid={r['case_id']:r for r in rows}
    template=Path(__file__).with_name('unaided_position_view.html').read_text('utf8')
    payload=json.dumps(dict(native=NATIVE,rows=rows),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (OUT/PAGE).write_text(template.replace('__DATA__',payload),'utf8')
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[],measured=True) for r in rows])
    save(OUT/'view-check.json',dict(page=PAGE,n=len(rows),field_hash=h[PAGE],
        checks=[dict(coordinate=c,row=byid[c['id']]) for c in checks['checks']]))
    for pos in range(4):
        for f in (0,1):
            for a,arm in enumerate(('color','shape')):
                subset=[r for r in rows if (r['frame'],r['attribute'])==(f,arm)]
                assert len(subset)==20
                assert sum(r['forecasts'][pos]==r['reference'] for r in subset)==s['cells'][f'after39/{pos}'][f][a]['hits']
    save(OUT/'validation.json',dict(provenance=s['provenance'],family_count=s['families'],primary_cells_recounted=16,
        direct_SVD_max_error=s['max_direct_error'],zero_diagonal=True,pre_request_bitwise_identical_pairs=40,
        permutations=1999,random_masks=16,parent_sha=h[PAGE],new_model_trials=0,causal_interventions=0))
    pnl=['# 不给颜色线索，模型在哪一步显出它记得的颜色？','',
        '本次重新读取本地 Qwen3-14B 的 80 次既有运行。20 个物名、两种问法，每种分别问颜色和形状。输入没有档案、示例、照片或提示色。目标是人类对该名称所指物体的典型颜色。人类参照、完整回答与研究人员从隐藏状态读出的颜色分别保存。',
        '','每次用另一种问法的 19 个物名训练一个线性读出器，再让它猜第 20 个物名的颜色。测试物体的两种请求共用同一把尺。在 11 色中分别记录猜中次数，以及参照色的得分领先其余十色平均值多少。每个物体轮流留出，两个方向使用同一批物名。已有发现样本、词频很低的颜色和截断回答均保留。',
        '','|最后一层 B39 的位置|问颜色猜中，直接／长句|问形状时猜中该物颜色，直接／长句|问颜色的平均领先分，直接／长句|最弱对照优势|位置校正 p|','|---|---:|---:|---:|---:|---:|']
    for p,label in enumerate(('物名最后一个词片','属性词','属性后的标点','生成前最后一个位置')):
        v=s['cells'][f'after39/{p}'];h0=lambda arm:' ／ '.join(str(v[f][arm]['hits'])+'/20' for f in range(2))
        margin=' ／ '.join(format(v[f][0]['mean_margin'],'.3f') for f in range(2))
        extra=(f"{s['statistics'][p-1]:+.4f}|{s['p_adjusted'][p-1]:.4f}" if p else '无|无')
        pnl.append(f'|{label}|{h0(0)}|{h0(1)}|{margin}|{extra}|')
    pnl+=['','原始指标 m = 参照色分数 − 其余十色的平均分。这些分数来自独立训练的读出器。对每个提问后位置，取两种句式下超过形状请求、物名位置、词频、粗类别、拼写、两个静态嵌入及该位置同幅随机对照的最小优势。随机对照保留每个原始分量的绝对值，每个家族独立打乱符号，平均 16 次。按整个物名家族同时置换人类色标 1999 次，并对三个位置取最大统计量。校正 p 衡量打乱标签后出现该结果的频率。它没有单独识别任何一条神经通路的因果效应。',
        '', '两种问法在物名位置的颜色与形状提示前缀完全相同，40 对原生状态也逐位相同。答前问颜色比问形状多猜中 4 和 6 题。属性后的标点虽然在连续得分上过门，长问法的首选命中只有 2/20，低于问形状的 4/20。过门量只说明正确色相对其余十色整体升分。',
        '', 'B20 的 MLP 输出单独拿出来，在答前问颜色时两种问法各猜中 4/20，问形状时为 4/20、5/20。此记录无法指出哪个单元保存颜色。静态物名末词片两种问法各猜中 3/20，物名全部词片嵌入均值各 1/20。单独看词并未稳定超过拼写或粗类别对照。',
        '', '圣诞树 christmas tree 在两个物名位置都被读成白色，到答前两次都读为绿色，模型也都答绿。樱桃 cherry 两次都实际答红，读出器两次都猜绿；每当留出樱桃时，训练集就没有红色物品。kiwi 的直接问法读出为绿，模型实际答棕；长问法模型答绿。原题没有指定果皮或果肉。所有逐题反例均可回查。',
        '', '20 个发现家族只有 8 种参照色；黑、橙、红、黄各一个，蓝、粉、紫没有参照物。两种问法共用物名，不能算两个独立样本集。原有完整生成行为门未过。后期显出的信号可以同时包含物体知识、属性选择和拟输出词，现有观察无法分摊三者，也无法排除早期存在其他形式的表示。',
        '', '下一阶段优先用有独立人类参照的新物名补齐每种受测颜色的多家族覆盖，分开果皮、果肉及状态。固定本轮读出器或预先锁定再训练方案，在未见句式下先验收完整自由回答，再在同一物名匹配输出形式的条件下逐段检验由物名到答前的写入。仅对行为和预测都过门的条件实施原模型等幅阻断与原生恢复，检验抑制上游写入能否选择性降低正确色的分数。技术复核用独立 SVD 从原坐标复算，全部主分析分数最大差异 '+format(s['max_direct_error'],'.2e')+'。',
        '',f"原始运行 {s['parent']}，本次已冻结离线分析 {s['run']}。执行 unaided_position_transfer.py history、freeze、analyse，随后生成报告、测试浏览器和中心读回。模型样本新增 0，模型前向和干预新增 0。",'',f'[逐题与原场 3D]({PAGE}) · [预测、真实回答及反例](case_results.jsonl)']
    (OUT/'研究结果.md').write_text('\n'.join(pnl)+'\n',encoding='utf8')

if __name__=='__main__':build()
