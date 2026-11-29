from collections import Counter,defaultdict
from pathlib import Path
from html import escape
import json,sys
from fresh_identity_view import render,PAGE
from vaw_state_colour import COLORS,OUT,PRIOR,read,save,file_sha

def review(w):
    s=read(w/'conclusion.json');rows=[json.loads(l) for l in (w/'case_results.jsonl').open(encoding='utf8')]
    cells=[json.loads(l) for l in (w/'cells.jsonl').open(encoding='utf8')]
    raw=defaultdict(list);independent={};missing=Counter()
    for k,source in s['source'].items():
        f=(PRIOR if source['reused'] else OUT)/source['file']
        assert file_sha(f)==source['sha256']
        for r in read(f):
            if r['object_name'].lower()=='banana':
                independent[str(r['instance_id'])]=(set(r['positive_attributes']),set(r['negative_attributes']))
    for r in rows:
        if r['name']=='banana':
            pos,neg=independent[r['case_id']]
            assert (pos&{'ripe'}!=set())==('ripe/explicit-not' in r['states'] and r['states']['ripe/explicit-not']==0)
            assert (neg&{'ripe'}!=set())==('ripe/explicit-not' in r['states'] and r['states']['ripe/explicit-not']==1)
        for cond,side in r['states'].items():
            if r['missing']:
                missing[r['name'],cond]+=1;continue
            for h in r['positive_hues']:
                raw[r['name'],cond].append([r['image'],side,h,f"{r['split']} · 实例 {r['case_id']} · 状态 {cond.split('/')[side]} · 肯定 {COLORS[h]} · 否定 {'、'.join(COLORS[k] for k in r['negative_hues']) or '无标注'}"])
    switches=[];items=[];cell_index={(r['name'],r['condition']):r for r in cells}
    for n,cond in sorted(set(raw)|set(missing)):
        r=cell_index.get((n,cond));parts=cond.split('/');description=f"0 = {parts[0]}，1 = "+('明确否定 '+parts[0] if parts[1]=='explicit-not' else parts[1])
        items.append(dict(id=n+'|'+cond,name=n+' · '+cond,aliases=[n,cond],points=raw[n,cond],text=description+f"。缺颜色或不合格的状态记录 {missing[n,cond]} 条。Qwen 原场无，材料阶段。"))
        if r:
            for stage,group in r['panels'].items():
                if all(g['images']>=(5 if stage=='train' else 3) and g['share']>=.6 and g['lead']>=.15 for g in group) and group[0]['mode']!=group[1]['mode']:switches.append((n,cond,stage))
    render(w,items,'同物名、状态与原照片的颜色标注',['照片 ID','状态两侧（见说明）','肯定颜色的基本色编号'])
    page=w/PAGE;html=page.read_text('utf8')
    html=html.replace('</body>','<details><summary>VAW 来源与研究许可</summary><a href="https://github.com/adobe-research/vaw_dataset">Pham 等，CVPR 2021</a><pre>'+escape((w/'LICENSE.md').read_text('utf8'))+'</pre></details></body>');page.write_text(html,'utf8')
    chosen=next(r for r in items if r['id']=='banana|ripe/explicit-not')
    save(w/'view-check.json',dict(page=PAGE,n=len(items),id=chosen['id'],raw=chosen['points'][0]))
    original=['2390866001','2365958002'];old={r['case_id']:r for r in rows if r['case_id'] in original}
    assert len(independent)==s['banana']['all'] and len(old)==2
    save(w/'validation.json',dict(checked_original_bananas=len(independent),original_examples=old,switches=switches,objects=len(items),colours=COLORS,scored=sum(not r['missing'] for r in rows)))
    lines=['# 同一个物名换状态，能稳定预测另一种主色吗？','',
      f"作者四个文件合计 {s['counts']['instances']:,} 个实物照片实例、{s['names']:,} 个名字。18 组状态反义词和 22 个状态的明确肯定／否定，逐实例与颜色交叉检查。{len(rows):,} 个实例有至少一种可分侧的状态标注，其中 {s['counts']['state plus colour instances']:,} 个同时有可用的肯定基本色。训练与合并验证／测试照片分别有 {s['train_images']:,}、{s['replica_images']:,} 张，按原图 ID 重合 {s['overlap_images']} 张。不同状态的两张照片可能拍了不同个体。",'',
      '状态必须有单独标注。例如明确否定“成熟”和直接肯定“未熟”分别计数，缺字段不能算否定。标注者可能同时利用外观推断状态和颜色。按每个物体的肯定色平分一票，再在同图同名同状态内平均，最后各图等权估计色名分布。主色须占至少 60%，领先次色至少 15 个百分点，两状态各有至少 5 张训练图和 3 张复核图，且两边主色在两批中按同一方向区分。','',
      '|物名与状态|训练照片数及两侧主色|复核照片数及两侧主色|','|---|---|---|']
    for n,cond in sorted(set((a,b) for a,b,_ in switches)|{('banana','ripe/explicit-not')}):
        r=cell_index[n,cond];v=[]
        for stage in ('train','replica'):
            v.append(' ／ '.join(f"{g['images']} 张，{g['mode'] or '无唯一主色'}"+(f"（{g['share']:.0%}）" if g['mode'] else '') for g in r['panels'][stage]))
        lines.append(f"|{n} · {cond}|{v[0]}|{v[1]}|")
    banana=cell_index['banana','ripe/explicit-not'];c=banana['panels']
    lines+=['',f"384 个名为 banana 的实例中，{s['banana']['ripe/positive']} 个明确肯定成熟，{s['banana']['ripe/negative']} 个明确否定成熟，无一个直接使用 unripe 属性。发现侧成熟的 {c['train'][0]['images']} 张有色照片中黄色占 {c['train'][0]['share']:.1%}，明确否定成熟的 {c['train'][1]['images']} 张都有绿色；留出侧明确否定成熟的两张分别为绿色和黄色。成熟侧也观察到棕色。上轮黄色香蕉 2390866001 缺成熟标签，绿色香蕉 2365958002 的作者标签确有“明确否定成熟”。这仅核实作者的标签，未取得采收时间或独立成熟度测量。",'',
      f"发现侧达到单批换色条件的物名与状态组合共 {sum(x[2]=='train' for x in switches)} 项，复核侧 {sum(x[2]=='replica' for x in switches)} 项，两批同时复制同方向的有 {sum(r['replicated'] for r in cells)} 项。父物品与部件实例之间没有直接配对字段，tree trunk 等字面组合不能证明属于哪一棵树。两批图出自同一资料体系，无法替代独立过程测量。",'',
      '缺口在于同物名、同状态、明确颜色这三个条件的交集，单纯增加普通照片会积累很多同类先验。当前严格物名家族门未过，没有运行新模型或改动神经元。下一步利用有明确处理时间或方式、同一食材部位的独立实验测色，将连续色度改变和基本色名切换分别检验。实物、照片、物名、状态对和已证因果的 39 个模型物类各计各的分母。','',
      '[逐实例照片状态与色标 3D]('+PAGE+') · [逐组统计](cells.jsonl) · [VAW 作者及数据说明](https://github.com/adobe-research/vaw_dataset)']
    (w/'研究结果.md').write_text('\n'.join(lines)+'\n','utf8')
    print(len(items),'name-state views, switches:',switches,flush=True)
if __name__=='__main__':review(Path(sys.argv[1]))
