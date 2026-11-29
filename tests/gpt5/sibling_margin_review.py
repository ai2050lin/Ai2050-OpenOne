"""Rebuild colour margins and cross-frame predictions, then render the measured questions."""
import json
from functools import lru_cache
import numpy as np
from scipy.stats import binomtest
from sibling_colour_margin import COLORS, CAP, ENTRY, OUT, ROOT, file_sha, read, rows, save
from within_class_colour import OUT as PHOTO_PAIRS, WN_SHA, taxonomy
from fresh_identity_view import PAGE,render

METHODS={'measured':'本问法原值','own':'同物对另一问法','photo':'物类照片先验','foil':'等幅近邻错配',
         'zero':'共同偏色','mlp4':'另问法 B39 四单元'}


def validate():
    cases=rows(OUT/'case_results.jsonl');by={c['case_id']:c for c in cases}
    pairs=rows(OUT/'pairs.jsonl');info=read(OUT/'conclusion.json')
    meta=read(OUT/'material.json');fits=read(OUT/'fits.json')
    assert len(by)==len(cases)==136 and len(pairs)==68 and len(set(meta['split']['calibration'])&set(meta['split']['evaluation']))==0
    for c in cases:
        assert len(c['scores'])==11 and len(c['gua'])==4 and c['completion'] is None
    def vec(p,key,fr):
        a,b=[by[k] for k in p['cases'][2*fr:2*fr+2]]
        if key=='mlp4':
            return np.array(a['gua'])[:,2]-np.array(b['gua'])[:,2]
        a,b=np.array(a[key]),np.array(b[key])
        if key=='train_mass':
            a,b=np.log(1+a),np.log(1+b)
        raw=a-b
        # Mean of all 11 pairwise margins anchored on each individual colour.
        return (raw[:,None]-raw[None,:]).mean(axis=1)
    max_error=0.;max_norm=0.;results=[]
    for fr in range(2):
        subset={r['family']:r for r in pairs if r['source_frame']==fr};fit=[subset[f] for f in meta['split']['calibration']]
        evals=[subset[f] for f in meta['split']['evaluation']]
        X=np.array([vec(r,'mlp4',fr) for r in fit]);y=np.array([vec(r,'scores',1-fr) for r in fit])
        s=np.linalg.norm(X,axis=0)/np.sqrt(len(fit));s[s==0]=1.
        Y=np.concatenate([y,np.zeros((4,11))])
        ridge=np.linalg.lstsq(np.vstack([X/s,np.eye(4)*np.sqrt(len(fit))]),Y,rcond=None)[0]
        def scalar(key):
            v=np.array([vec(r,key,fr) for r in fit]).ravel()
            return max(0.,np.linalg.lstsq(v[:,None],y.ravel(),rcond=None)[0].item())
        k=scalar('scores');kp=scalar('train_mass')
        assert abs(k-fits[fr]['gain'])<1e-11
        for r in evals:
            src=vec(r,'scores',fr);actual=vec(r,'scores',1-fr);own=src*k
            controls=[]
            for f in fit:
                v=vec(f,'scores',fr)
                if np.linalg.norm(v)>0:
                    for orientation in (1,-1):
                        unit=v/np.linalg.norm(v)*orientation
                        controls.append((np.dot(unit,src),f['family'],unit))
            _,other,unit=max(controls,key=lambda v:v[0])
            pred={'own':own,'foil':unit*np.linalg.norm(own),'zero':np.zeros(11),
                  'photo':kp*vec(r,'train_mass',fr),'mlp4':vec(r,'mlp4',fr)/s@ridge}
            assert other==r['foil_family']
            max_norm=max(max_norm,abs(np.linalg.norm(pred['foil'])-np.linalg.norm(own)))
            for m,value in pred.items():
                max_error=max(max_error,float(np.max(abs(value-r['predictions'][m]))),
                    abs(np.linalg.norm(value-actual)/np.sqrt(11)-r['rmse'][m]))
            assert np.allclose(actual,r['contrast'],atol=1e-10)
        for t in [t for t in info['tests'] if t['source']==fr]:
            gain=[r['rmse'][t['baseline']]-r['rmse'][t['candidate']] for r in evals]
            wins=sum(x>0 for x in gain)
            p=binomtest(wins,len(gain),alternative='greater').pvalue
            assert wins==t['wins'] and abs(p-t['p'])<1e-12 and abs(np.mean(gain)-t['mean_gain'])<1e-12
            assert t['pass_gate']==(p<=.05 and np.mean(gain)>=.10)
        results.append({m:float(np.mean([r['rmse'][m] for r in evals])) for m in METHODS if m!='measured'})
    assert max_norm<1e-10 and max_error<1e-8
    ev=[r for r in pairs if r['split']=='evaluation' and r['source_frame']==0]
    verified=[]
    for r in ev:
        a,b=[by[k] for k in r['cases'][:2]]
        i,j=(int(np.argmax(c['train_mass'])) for c in (a,b))
        if i==j:continue
        targets=[]
        for f in range(2):
            c,d=[by[key]['scores'] for key in r['cases'][2*f:2*f+2]]
            targets.append((c[i]-c[j])-(d[i]-d[j]))
        def share(c):
            h=c['held_mass'];return (h[i]-h[j])/sum(h)
        photo=share(a)-share(b)
        assert np.allclose(targets,[r['source_physical_margin'],r['target_physical_margin']]) and abs(photo-r['held_photo_margin'])<1e-10
        verified.append([*targets,photo])
    mat=np.array(verified)
    assert len(mat)==info['physical']['families'] and np.all(mat>0,axis=1).sum()==info['physical']['both_positive_photo_positive']
    assert file_sha(PHOTO_PAIRS/'wordnet.zip')==WN_SHA
    offsets,network,*_=taxonomy()
    @lru_cache(None)
    def ancestry(o):
        return {o}.union(*(ancestry(parent) for parent in network[o][1]))
    composition={split:{group:sorted({c['family'] for c in cases if c['split']==split
                         and offsets[group] in ancestry(offsets[c['sense']])})
                         for group in ('artifact.n.01','animal.n.01')} for split in ('calibration','evaluation')}
    validation=dict(family_rmse=results,max_recomputed_error=max_error,max_output_norm_difference=max_norm,composition=composition,
        validation_tests=len(info['tests']),families_evaluated=len(ev),source_entry=file_sha(ENTRY))
    save(OUT/'validation.json',validation)
    return by,pairs,info,meta,validation


def render_view(by,pairs):
    items=[]
    for r in pairs:
        fr=r['target_frame'];values={'measured':r['contrast'],**r['predictions']}
        ordered=[by[k] for k in r['cases']]
        a,b=ordered[:2]
        points=[[m,i,float(values[method][i]),METHODS[method]+' · '+colour]
                for m,method in enumerate(METHODS) for i,colour in enumerate(COLORS)]
        for c in ordered[2*fr:2*fr+2]:
            sources=dict(actual=r['contrast'],predictions=r['predictions'],foil_family=r['foil_family'],
                source_frame=r['source_frame']+1,target_frame=fr+1,unit_order=[8578,720,6346,16269],
                gua_fields=['G','U','SiLU(G)×U'],colors=COLORS,originals=ordered,rmse=r['rmse'])
            label='家族留出' if r['split']=='evaluation' else '校准'
            items.append(dict(id=c['case_id'],name=f"{c['name']} · 问法 {fr+1}",aliases=[c['name'],c['sense']],points=points,source=sources,
                text=f"{a['name']} 减 {b['name']} · {label} · 问法 {r['source_frame']+1} 预报 {fr+1}。本题原生首词 {c['first_token']!r}（{c['first_id']}）。完整续写无，原采集仅一步。"))
    render(OUT,items,'同类物名的颜色分差跨问法预测',['0 原值 / 1 同物对 / 2 照片 / 3 错配 / 4 零 / 5 四单元','十一种基本色的原索引','A 减 B 的居中分差（logit）'])
    lim=float(np.ceil(max(abs(p[2]) for i in items for p in i['points'])))
    path=OUT/PAGE;html=path.read_text('utf8')
    html=html.replace('逐照片原始观察','两种原题、首词、四单元原值与逐色预测')
    html=html.replace("colorscale:'Viridis',cmin:0,cmax:r.source?4:10",f"colorscale:'RdBu',cmin:{-lim},cmax:{lim}")
    old="JSON.stringify({colors:r.color_codes,signed_confidence:'正值为肯定，负值为否定；绝对值为原把握度编码。0 表示无该属性字段。',observations:r.source},null,1)"
    assert old in html
    path.write_text(html.replace(old,'JSON.stringify(r.source,null,1)'),encoding='utf8')
    chk=read(OUT/'view-check.json')
    reps=[next(i for i in items if i['id']==r['cases'][2*r['target_frame']])
          for r in [next(r for r in pairs if r['split']=='evaluation' and r['source_frame']==f and r['family']=='box.n.01') for f in [0,1]]]
    save(OUT/'view-check.json',chk|dict(scale=[-lim,lim],panels=[dict(id=r['id'],raw=r['points'][0],text=r['text'],
        first=next(c for c in r['source']['originals'] if c['case_id']==r['id']),target=r['source']['target_frame']) for r in reps]))


def report(by,pairs,info,meta,valid):
    ev=[r for r in pairs if r['split']=='evaluation']
    rows_out=[]
    for method in ('own','foil','photo','zero','mlp4'):
        e=valid['family_rmse'];rows_out.append(f"|{METHODS[method]}|{e[0][method]:.3f}|{e[1][method]:.3f}|")
    body='\n'.join(rows_out)
    examples=[]
    for fam in ('box.n.01','canopy.n.03','tube.n.01'):
        r=next(r for r in ev if r['family']==fam and r['source_frame']==0)
        a,b=[by[k]['name'] for k in r['cases'][:2]]
        examples.append(f"|{a} / {b}|{' / '.join(r['modal'])}|{r['source_physical_margin']:+.3f}|{r['target_physical_margin']:+.3f}|{r['held_photo_margin']:+.3f}|")
    group='\n'.join(examples)
    comparisons=[]
    for f in (0,1):
        for m in ('own','mlp4'):
            t=[v for v in info['tests'] if v['source']==f and v['candidate']==m]
            comparisons.append(f"|{f+1} → {2-f}|{METHODS[m]}|"+'、'.join(f"{METHODS[v['baseline']]} {v['wins']}/22（{v['mean_gain']:+.3f}）" for v in t)+'|')
    controls='\n'.join(comparisons)
    phys=info['physical']
    report=f"""# 同一对真实物名换个问法，哪些颜色还会一起上升或下降？

用此前已在项目中分析过的 34 个非植物直接上位类。每类两个真实物名，两种固定问法，总计 136 道旧题。按事前冻结的家族散列分成 12 个校准、22 个评估，每个家族的两名两问全部归同组。按 WordNet 复查，校准有 {len(valid['composition']['calibration']['artifact.n.01'])} 个制品家族、{len(valid['composition']['calibration']['animal.n.01'])} 个动物家族，评估有 {len(valid['composition']['evaluation']['artifact.n.01'])} 个制品家族、{len(valid['composition']['evaluation']['animal.n.01'])} 个动物家族。因此本批评估来自制品，也只检验两套已知问法。同一批物名的训练和验证按本次新指标隔离，既往曝光仍保留。父档照片有 4,578 张、7,327 个实物实例，模型只读物名和文字，从未看到照片。

原题只存全词表首词和十一色色词分数。用原生分数组成向量 z，把两物名 A、B 的差居中，d＝z(A)−z(B)−mean[z(A)−z(B)]。d 中任意两个坐标再相减，就是两种颜色实际竞争分差在两物名之间的变化。预测器从同一对名字在一种问法的 d 预报另一问法的 d，在 12 个其他家族上只拟合一个非负倍率。它需要知道该物对在第一问法的真实分数。另以零向量、训练照片分布、以及在校准家族中挑方向最相似的物对作基线；错配方向允许反号并严格匹配预测向量长度。另一读出只用源问法 B39 的四个冻结激活（8578、720、6346、16269）拟合岭回归。

|预测来源|问法一预报二，平均逐家族 RMSE|问法二预报一，平均逐家族 RMSE|
|---|---:|---:|
{body}

|方向|被评价的方法|逐项胜出的家族数及平均误差下降（logit）|
|---|---|---|
{controls}

冻结门要求两个方向都胜过每项预定基线，平均误差各至少降低 0.10 logit，22 个家族的单侧符号检验 p ≤ 0.05。相同物对的源分差过门，两个方向胜过等幅近邻错配 22/22、20/22。四单元预测未过门，两个方向都没有一个家族优于同物对源分差。符号检验的名义功效在真实胜率 0.80、0.65 时分别约 {meta['power_at_80']:.0%}、{meta['power_at_65']:.0%}，前提是家族独立。跨方向是相同物名的重复测量；若上位类仍有更粗的类群关联，有效独立数会减少。

## 能否说对实际的颜色

22 个评估家族中，{phys['families']} 对的训练照片主色不同。用两种主色在各自留出照片中的标注份额核验，{phys['photo_positive']}/{phys['families']} 对的物类分布都朝各自参照色分开。在两种问法的模型分数上，朝参照方向分开的有 {phys['both_positive']} 对，两问都反向有 {phys['both_negative']} 对，换问法变号或含零的有 {phys['mixed_or_tied']} 对。另外十对的训练主色相同，这个双主色比较无定义，仍进入十一色预测。下表的模型值是两物名在 A 主色与 B 主色上的双差；照片栏按实例内多色均分、再按物类取份额，两种量的单位不同。

|物名 A / B|照片训练主色|问法一，logit|问法二，logit|留出照片份额双差|
|---|---|---:|---:|---:|
{group}

照片先验以体裁相同的训练标注估计物类颜色；模型回答可同时含有拼写、习惯搭配、对象身份和固定模板的偏好。跨问法保持一部分偏好不等于掌握具体实例知识。旧题仅生成一步，本轮没有测量完整回答、实际神经元扰动剂量或其因果作用。两种问法各有一个冻结的写法，更大范围的同义改写不在样本内。匹配的是预测方向的数值幅度，尚未对模型施加匹配扰动。四单元源于早先的红蓝长档案，与绿灰物类 52 候选属于不同集合。

## 下一项验证

优先为无颜色提示的同类实物准备此前未用的物名及第三种问法。用同物异名、异物相似拼写、同类异色与异类同色构成可分辨的对照，先在新家族预测相对分差，再分别核对实物分布和完整自由答词。如果名称信号能跨别名并超越拼写和同类基线，才在冻结部件的前提下检验名字位置的取值、残差旁路和 B39 G/U 写回。每个真实阻断另设等幅原生对照、精确恢复和非颜色输出副作用检查。保留植物和兄弟类旧封存题。此次增加的是预测同一模型偏好的证据，物品到颜色知识的因果主干仍待验证。

源运行见 history.json；本轮 {info['run']}。sibling_colour_margin.py register / analyse 完成查重冻结与分析。独立按逐色两两相减重建分差，并用增广矩阵最小二乘复算岭预测、以双方向枚举重建等幅错配。逐项重算 14 个胜数与符号检验，预测及误差最大偏差 {valid['max_recomputed_error']:.3g}。无新增 GPU 前向。

[同物原题、十一色预测与四单元原值的 3D 回放]({PAGE}) · [完整逐题数据](case_results.jsonl)
"""
    (OUT/'研究结果.md').write_text(report,encoding='utf8')


if __name__=='__main__':
    data=validate()
    render_view(data[0],data[1]);report(*data)
    print('Recomputed predictions, controls and physical margins. Generated report and replay.')
