"""Summarize the physical, behavioural and path evidence with original counterexamples."""
from pathlib import Path
import shutil
import sys
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from flower_name_native_transfer import D,BASE,read,rows
from close_flower_name_path import archive,memo
TITLE='几十万真实物品的颜色与模型选词电路'
NAME=TITLE+'-研究总结.md'
def report(w):
    rep=read(w/'conclusion.json');v=read(w/'reserve-validation.json');rs=rows(w/'case_results.jsonl');c=rep['candidate'];bg=rep['behavior'];ca=rep.get('causal')
    earlier=ROOT/read(BASE/'work.json')['path'];screen=ROOT/read(BASE/'source-screen/work.json')['path'];parent=read(earlier/'conclusion.json')
    lines=['# '+TITLE,'',
    '目前可用的数据支持三种精度不同的结论。可以预测许多物类的常见颜色；可以用换名实验解释模型的一部分颜色偏好；已有少数注意力头和末层单元组通过了特定任务的因果检验。要鉴别“这个物种的花究竟什么颜色”，还需要模型能把同属的异色物种分开，并且这种知识能在独立对象上沿内部路径得到验证。','',
    '## 实物世界有什么规律','',
    '|真实依据|已核查的规模|能解释什么|','|---|---:|---|',
    '| 植物开放花朵的典型色 | 269,720 个标准化物种名中，119,522 个有花色参照 | 107,180 个只有一个数据库记录，7,651 个跨库一致，4,691 个有分歧。在 1,569 个多来源一致的留出物种中，全局最常见色命中 38.56%，利用同属其他植物后达到 69.47%。 |',
    '| 照片中的物体 | 957,685 个带色实例，760,742 个能唯一对应 4,312 个词义 | 对 150,372 个留出实例，全局常见色、Qwen 看物名猜色、同类照片训练频率的命中份额为 27.89%、34.89%、48.40%。模型看的是文字。 |',
    '| 商品目录 | 145,615 个去重商品编号；6,674 项有单类型、主图、单基本色 | 就算知道样本中每类最有利的颜色，只用商品类型也只能命中 38.85%。同类可因款式和版本具有不同颜色。 |','',
    '一个可检验的外部规律是按“物品身份、类别、所问部位、状态、观测来源”估计颜色分布。叶、花和果需要分别记录，同一商品也可能有不同配色。照片数、款号数、物种数和已经做过神经元干预的物类数分别计数。[植物资料](https://doi.org/10.5281/zenodo.19130722) · [ABO 商品目录](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) · [CoDa 人类典型色研究](https://arxiv.org/abs/2110.08182)','',
    '## 当模型只看名字，哪个因素在改变答词','',
    '上一轮按概率抽取 192 个物种、170 个属，Qwen3-14B 在两种问法的加权花色命中率为 44.0%、46.8%，同属资料基线为 66.8%。新实验在两个属中找到相同的两个种加词，四种植物全部真实存在。每条对照只改名字的一半，保持题目、部位、分词位置与长度。发现、确认、干预保留各 24 个独立四格，属和种加词均不跨组重复。单属换词效应同时检验整句生成、颜色概率和四格模式。','',
    '|独立阶段 / 问法|换属名后改色词|换种加词后改色词|与资料花色一致|异色四格全部正确|','|---|---:|---:|---:|---:|']
    for label,g in [('发现',parent['gates']['discovery']),('确认',parent['gates']['confirm']),('留出',bg)]:
        for f in g['frames']:
            mt=f['metrics'];lines.append(f"|{label} {f['frame']+1}|{mt['switch_g']['mean']:.1%}|{mt['switch_e']['mean']:.1%}|{mt['truth_hits']['mean']:.1%}|{f['all_varied']}/{f['varied']}|")
    lines+=['','两种问法重复测量同一批物种。上述专门配平的 288 种、576 道实际完整作答，不宜当作全体物种的随机样本。在限定枚举的 13,121 组等长且词频接近的四格中，只有 1 组四种花色全都跨库一致。词根名单也会遗漏可能的颜色线索，例如 coccinea。本实验测的是原模型在给定文字条件下的作答行为。','',
    '有一个能直接看出问题的四格。Faramea bahiensis 的资料为白，Faramea brevipes 为绿，模型在同一问法中都答白。Tragia bahiensis 的资料为绿，Tragia brevipes 为白，模型都答绿。同属答词一致，物种资料却在四格中交叉。这使“名字能触发颜色”与“掌握具体物种的真实颜色”成为两个可分别验证的命题。','',
    '## 从名字到色词，中间定位到了哪里','',
    f"已通过的两轮行为使我们能只用发现组 192 题追踪选词。遍查 Qwen3-14B 的 40 层、每层 40 个查询头，对属名、种加词和名字后的第一个 token 分别计算 zₛ=Σⱼ∈ₛ pⱼVⱼ，再检查输出投影 Wₒzₛ。B{c['block']}/H{c['head']} 的属名写入在两问法只换属时相距 {c['base'][0]:.2f}、{c['base'][1]:.2f}，减去种加词等对照的最大值后仍有 {c['score'][0]:.2f}、{c['score'][1]:.2f}。目标是来源写入的残差 L2 距离。192/192 题的 B39 原场和首词与原行为运行精确一致。",'',
    f"末层按 Aᵢ·∂F/∂Aᵢ 选出 B39 的 {', '.join(map(str,c['units']))}。F 指本题答色相对于换属后答色的首词组分差。Aᵢ=SiLU(Gᵢ)Uᵢ，单元写入为 Aᵢ Wdown[:,i]。跨问法的正归因用于冻结候选。后续按预注册独立检验其恢复作用。",'',
    '## 独立原模型干预','']
    if not ca:
        lines+=['第三批仍然能看到换属名比换种加词更容易改答。冻结门还要求每种问法至少 40% 的四格严格地“同属两种都同答，另一属的两种都给出另一个颜色”。24 组至少须达 10 组。','']
        for f in bg['frames']:
            ds=f['metrics']['delta_switch'];tv=f['metrics']['delta_tv']
            lines.append(f"留出问法 {f['frame']+1}：严格随属模式 {f['shapes'].get('genus',0)}/24，混合 {f['shapes'].get('mixed',0)}/24。相比换种加词，换属改答率多 {100*ds['mean']:.1f} 个百分点，99% 整组区间 [{100*ds['lo']:.1f}, {100*ds['hi']:.1f}]；十一色概率的平均总变差多 {tv['mean']:.3f}。分开评分时，资料色命中 {f['metrics']['truth_hits']['mean']:.1%}。")
        lines+=['','第二问法还出现 2 组严格随种加词变化的四格，11 组混合。该问法单独通过输出概率交互门，第一问法未通过，两问法未共同确认交互。由于第二问法只有 9 个严格随属四格，两问法共同的属名行为门未过。事先冻结的 192 道干预全部跳过；192 道自然生成及各题 B39 全宽原值保留。对无资料的真实植物，B28/H6 与 B39 八单元的因果作用仍待检验。','']
        by={}
        for q in rs:by.setdefault((q['family_id'],q['frame']),[]).append(q)
        from flower_rectangle_material import shape
        for fam,fr in by:
            ordered=lambda f:sorted(by[(fam,f)],key=lambda r:(r['i'],r['j']))
            if fr==0 and shape([q['word'] for q in ordered(0)])=='genus' and shape([q['word'] for q in ordered(1)])=='mixed':
                lines+=['同一组植物改问法就失去严格模式。'+'；'.join(f"{r1['noun']} 资料 {r1['expected']}，两问分别答 {r1['word']} / {r2['word']}" for r1,r2 in zip(ordered(0),ordered(1)))+'。',''];break
        lines+=['下一项先检索历史，把已有三批家族与六个原问法交叉配平。当前每批家族只见过自己那两个问法，群体差异与整句措辞同时改变。复用已测 576 道，补尚未测的“同一家族换到另一批的问法”，分开估计家族、问法与二者交互对纯属和混合答词的作用。单独预注册连续色词分差是否值得追踪，在全新家族验证后再研究原生路径。现有留出按此次原判定结案。','']
    else:
        lines+=[f"行为复现后，在 {rep['edits']} 道独立原题上干预。把同一种加词但另一属的头写入替换到当前题的属名来源，再从该层向后真实前向。共同剂量取属名与种加词自然变化中较小的投影长度，在 BF16 落点核对 0.95–1.05；另对完整天然换属量设置同幅旋转。恢复原头后与原始运行精确一致 {v['exact']}/{rep['measured']}。完整源头门{'通过' if ca['source_pass'] else '未通过'}，八单元乘积恢复门{'通过' if ca['product_pass'] else '未通过'}。", '',
        '|独立问法|换属来源使本词相对另属答色的分差平均下降|改变第一词|移除属名来源改变第一词|','|---|---:|---:|---:|']
        for f in ca['frames']:lines.append(f"|{f['frame']+1}|{f['genus_margin_drop']:.3f} logit|{f['genus_first_changes']}/96|{f['deleted_first_changes']}/96|")
        lines+=['','分差以原题与换属题自然作答不同的配对计。首词改变包括所有题。下表每格依次给出通过剂量和恢复条件的家族数 / 有有效色词对照的家族数、相对对照的平均效果（logit）和 99% 整家族区间。事前要求不少于 12 个家族且不少于可比较家族的 80%，头对照平均优势须超过 0.25、末层恢复超过 0.10，两问法下界都须为正。','','|原生比较|问法一|问法二|两问均过门|','|---|---|---|---|']
        names={'matched_genus-rotate':'共同剂量换属与旋转','matched_genus-epithet_control':'共同剂量换属与种加词来源','genus-rotate_full':'完整换属与全量旋转','G-G_rot':'恢复八单元 G','U-U_rot':'恢复八单元 U','A-A_rot':'恢复八单元乘积','bypass-bypass_rot':'恢复进入末层 MLP 前的残差写入项','other-other_rot':'恢复其余 MLP 单元乘积'}
        for k,l in names.items():
            vals=[]
            for f in ca['frames']:
                z=f['routes'][k];vals.append(f"{z['valid']}/{z['informative']} · "+(f"{z['avg']:+.3f} [{z['ci99'][0]:+.3f}, {z['ci99'][1]:+.3f}]" if z['ci99'] else '无'))
            lines.append('|'+l+'|'+'|'.join(vals)+'|'+('是' if k in ca['replicated'] else '否')+'|')
        lines+=['','源头变化、G、U、乘积和残差可同时起作用。对受扰状态分别恢复一项得到的数值不宜相加为贡献百分比。被排除的剂量不匹配题和同答题仍可在逐题回放中查到。','']
        for label,pred in [('换属来源改了第一词',lambda r:r['edit']['tops']['genus']!=r['first_token_id']),('属名来源被换掉，原词仍胜出',lambda r:r['edit']['tops']['genus']==r['first_token_id'] and r['edit']['contrast']),('干预使原词的分差反而扩大',lambda r:r['edit']['contrast'] and r['edit']['margins']['genus']>r['edit']['margins']['native'])]:
            ex=next((r for r in rs if pred(r)),None)
            if ex:
                e=ex['edit'];m=e['margins'];delta=f"，分差 {m['native']:.3f} → {m['genus']:.3f}" if m else ''
                lines.append(f"{label}。{ex['noun']}，问法 {ex['frame']+1}，资料 {ex['expected']}，自然回答 {ex['word']}，换属原题回答 {e['other']}。首 token ID {ex['first_token_id']} → {e['tops']['genus']}{delta}。")
        lines.append('')
    lines+=['## 与已经验证的真实物品电路如何连接','',
    '常见照片物品中，在 27 个绿、12 个灰物类上，分别抑制 B39 两个 32 单元组会削弱相应色词。两组交集 12 个。hill 原题抑制绿组后第一词从 green 变为 brown，等幅旋转仍答 green；恢复后 78/78 题精确复原。这是末层写词的一段原模型证据。已有两行真实品种档案中，B28/H21 能改变竞争行对输出的影响。那是根据题面查资料的任务。无资料属名题的 B28/H6 与查表的 B28/H21 需分开登记。编号同属一层并不能说明两者存储相同知识。','',
    '几十万种实物还缺一条从具体身份（含部位与状态）到实际颜色知识、再到最后选词的可推广路径。当前最可行的是复用可区分的三类题：同属异色物种、同一身份的不同部位/状态、同类别的独立款式。每个行为先与同类统计和换名负对照比较，再在行为可靠的独立家族中，用冻结部件和等幅原生干预预测哪一个颜色上升。把“参照可查”“模型答对”“换哪个字会改答”“哪段原生路径经干预可复现”四种结果逐条保存。颜色预测还要允许概率分布、多色和来源分歧。该研究检验文本模型与颜色知识的联系，没有测量反射光谱或着色化学成因。','',
    f"模型快照 1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce，BF16。四格行为 {parent['run']}，选源与归因 {read(screen/'conclusion.json')['run']}，独立留出 {rep['run']}。"]
    txt='\n'.join(lines)+'\n'
    (D/NAME).write_text(txt+f'\n[无资料逐题干预与 3D](../../routine-work/{w.name}/reserve-3d.html) · [来源头 3D](../../routine-work/{screen.name}/genus-source-3d.html) · [四格对照](../../routine-work/{earlier.name}/rectangle-3d.html) · [留出归档](closeout.json)\n',encoding='utf8')
    (w/'final-report.md').write_text(txt+'\n[独立原题三维](reserve-3d.html)\n',encoding='utf8')

if __name__=='__main__':
    mode=sys.argv[1];w=Path(sys.argv[2]).resolve(strict=True)
    if mode=='report':report(w)
    elif mode=='archive':
        assert not read(w/'reserve-browser.json')['errors'];archive(w,D,{'final-report.md':'derived','reserve-lookup.sqlite3':'derived','reserve-validation.json':'reproducibility','reserve-browser.json':'reproducibility','reserve-3d.html':'derived'},['flower_name_native_review.py','flower_name_native_view.html','test_flower_name_native.cjs','build_object_colour_index.py'])
    elif mode=='memo':
        assert (BASE/'source-screen/closeout.json').is_file()
        for n in ('reserve-browser-tmp','tmp'):
            f=w/n
            if f.is_dir() and f.resolve().parent==w and not any(f.iterdir()):f.rmdir()
        body=(w/'final-report.md').read_text(encoding='utf8').split('## 独立原模型干预')[1].split('[独立原题三维]')[0].replace('\n## ','\n### ')
        memo(3152,'全新真实植物属：来源头及末层八单元的独立原生验证',body+f"\n运行 flower_name_native_transfer.py freeze、run_routine_test.py -- collect；复核 flower_name_native_review.py、test_flower_name_native.cjs 与归档脚本。清理仅本轮空目录。[系统总结](../../../{(D/NAME).relative_to(ROOT).as_posix()}) · [逐题三维](../../../{(w/'reserve-3d.html').relative_to(ROOT).as_posix()})",read(D/'closeout.json'))
