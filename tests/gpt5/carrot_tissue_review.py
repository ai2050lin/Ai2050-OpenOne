from collections import defaultdict
from pathlib import Path
import json,math,sys
from fresh_identity_view import render,PAGE
from carrot_tissue_colour import read,save

def report(w):
    s=read(w/'conclusion.json');src=read(w/'source-fields.json')
    rows=[json.loads(l) for l in (w/'case_results.jsonl').open(encoding='utf8')];by={r['case_id']:r for r in rows if 'lab' in r}
    assert by['fresh/inner/uncooked']['lab']==[50.4,24.7,29.5] and by['fresh/inner/microwaved']['lab']==[53.4,15.2,21]
    items=defaultdict(list);diffs=[];methods=['boiled','steamed','microwaved']
    for r in by.values():
        b=by[r['state']+'/'+r['part']+'/uncooked'];assert abs(math.dist(r['lab'],b['lab'])-r['deltaE76'])<1e-12
        L,a,b=r['lab'];items[r['state']+'/'+r['part']].append([a,b,L,f"{r['method']} · 均值 L*, a*, b* {r['lab']} · 标准差 {r['sd']} · ΔL* {r['delta'][0]:+.2f}"])
    for state in ('fresh','frozen'):
        for part in ('inner','outer'):items.setdefault(state+'/'+part,[])
    plot=[dict(id='carrot/'+k,name='carrot · '+k,aliases=['carrot','胡萝卜'],points=points,text='按同一组织和起始状态与未加热对照计算。' if points else '无 · 该表的原始测量行未取得。') for k,points in sorted(items.items())]
    render(w,plot,'胡萝卜内外组织处理前后的实测坐标',['a* 绿到红','b* 蓝到黄','L* 明度'])
    page=w/PAGE;html=page.read_text('utf8').replace('cmin:0,cmax:r.source?4:10','cmin:0,cmax:100').replace('无 · 没有较有把握的肯定色标','无 · 未取得该组织的坐标');page.write_text(html,'utf8')
    for m in methods:
        for group,left,right in [('鲜样内减外','fresh/inner','fresh/outer'),('冻样内减外','frozen/inner','frozen/outer'),('内层冻减鲜','frozen/inner','fresh/inner'),('外层冻减鲜','frozen/outer','fresh/outer')]:
            ra,rb=[by.get(k+'/'+m) for k in (left,right)]
            if ra and rb:diffs.append(dict(group=group,method=m,deltaL_interaction=ra['delta'][0]-rb['delta'][0]))
    save(w/'validation.json',dict(norms=len(by),signed_interactions=diffs,printed_checked=['fresh/inner/uncooked','fresh/inner/microwaved'],source_full=src['full']))
    body=['# 加热会让胡萝卜的每个部位都变暗吗？','',
          f"在 2016 年的独立实物研究中，对 {s['conditions']} 个已取得原值的处理按相同起始状态和组织部位重算。明度下降 {len(s['darker'])} 项，上升 {len(s['lighter'])} 项，持平 {len(s['unchanged'])} 项。鲜胡萝卜内层在未加热、煮、蒸和微波条件的 L* 依次为 "+'、'.join(f"{by['fresh/inner/'+m]['lab'][0]:g}" for m in ['uncooked',*methods])+'。因此，煮后变暗，而该研究的微波内层变亮 3.0 个 L* 单位。','',
          '对每个组织算 ΔL* = L*处理 − L*同组织未烹调，再分别比较同一方法的内外层和加热前鲜冻状态。比较的是实验组均值，不重构逐样本测量，也不把标准差误作独立样本量。不同论文的加热方式、取样部位、样本来源和加工历史并不相同。已见部分出版结果，本次是逐表复核。','',
          '|起始状态／组织|煮后 ΔL*|蒸后 ΔL*|微波后 ΔL*|','|---|---:|---:|---:|']
    for k in sorted(items):
        body.append('|'+k+'|'+ '|'.join(f"{by[k+'/'+m]['delta'][0]:+.1f}" if k+'/'+m in by else '无' for m in methods)+'|')
    if diffs:body+=['','已保存同部位鲜冻差及同起点内外差的逐方法对照，可从 validation.json 复算。']
    body+=['',('两份原表取得完整 XML，并保留其 SHA-256、原始数字和标准差。' if src['full'] else '本机未能核验完整出版 XML。只登记原论文公开索引所列的表 2 鲜样内层，已保留逐字段转录、出处和缺文件原因。其余组织不作任何估计。'),
           '2024 年实验两个食材切块顶面共有八项处理，八项明度均降低。这里的反例限定了这个结果的适用范围。连续色度加深或变亮不一定跨越基本色词的命名边界；上述两研究均没有在此条件下采集说话者的完整色名回答。物品身份、部位与过程可以改变颜色量，但本阶段没有新 Qwen 前向或神经元干预。','',
           '[各部位 3D 原值]('+PAGE+') · [逐条件测量、差值及缺测](case_results.jsonl) · [Paciulli 等原始研究](https://doi.org/10.1007/s13197-016-2229-5)']
    if (w/'source-retry.json').exists():
        retry=read(w/'source-retry.json')
        if not retry['verified']:body+=['',f"完整表的第一次读取超时，从同一来源重试也未取得文件，记录为 {retry['error']}。"]
    (w/'研究结果.md').write_text('\n'.join(body)+'\n','utf8')
    (w/'物品颜色与选词电路-阶段总结.md').write_text('''# 物品颜色、观察状态与模型选词

此前已找到绿灰选词的末层写入，适用于 39 个常见物类；十万级物种参照与这个因果覆盖数分别计数。新一轮解决的是上游证据中的一个问题：给模型一个物名和状态时，实验者能否预先知道该用哪种实物颜色作参照？

|证据|本轮取得的结果|能据此判断什么|
|---|---|---|
|照片中的状态与色标|260,895 个实例中 18,244 个有可分侧状态和肯定色，40 种对照均未找到在两批照片中重复达到典型色分离条件的物名。|主动标注同状态与颜色是可行的，但同一状态仍有异色，观察者也可能靠外观判断成熟。|
|已独立施加的处理|2024 年南瓜和胡萝卜切块顶面，八个处理的明度全部下降。独立研究中，鲜胡萝卜内层微波后明度由 50.4 升到 53.4。|实物颜色取决于部位和处理。测得坐标移动还需要人的命名数据才能确认是否跨了色词边界。|
|模型电路|本轮没有达到常见物名家族的材料门，未新增 Qwen 前向。B39 绿灰各 32 个单元、共享 12 个的既有范围保留，B29/H14 到 B39 的普适路径仍待证。|应先挑能让模型在独立原题真实换词的条件，再从状态词或物名所在位置追踪注意力来源、残差与 G/U。|

下一阶段优先查找在**独立指定的处理条件**下有**人类实际基本色词**的实物记录。复用已有的色卡命名资料时，先核对光源、标准观察者及适用刺激，再检验命名预测；不能把连续色度差直接指定为某个英语词。香蕉的单复数以及同一篇文章中多个测量均不能增加独立物类数。

[以前各实验的系统总结](../../vaw_colour_polarity_v1/物品颜色与选词电路-系统总结.md) · [照片状态与颜色](../run-8kj3afpq/研究结果.md) · [热处理切面实测](../run-u78mk7el/研究结果.md) · [胡萝卜部位反例](研究结果.md)
''','utf8')
if __name__=='__main__':report(Path(sys.argv[1]))
