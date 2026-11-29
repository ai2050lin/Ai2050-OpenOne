"""Close the egg-ground-colour audit once figures, original floats and centre agree."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from close_sibling_capacity import common_roles, finish, publish
from eggshell_source_audit import OUT, ROOT, TITLE, WHY, file_sha, read
from eggshell_view import PAGE
from build_object_colour_index import lookup

def report():
    c=read(OUT/'conclusion.json');p=read(OUT/'proxy.json');b=read(OUT/'browser.json');q=read(OUT/'validation.json');s=read(OUT/'successor-inventory.json')
    assert b['cases']==q['cases']==c['total_cases'] and b['errors']==[]
    assert len(c['paired_upper']['family'])==c['qualified_pairs']==0
    note='后续包已验哈希，目录中有 '+ '、'.join(v['name'] for v in s['files'][:8])+'。' if s['files'] else '已取得后续包的题名、大小和作者 MD5；本次公开下载未获得可验字节，内部字段待核。'
    text=f"""# {TITLE}

问题是，只给具体鸟名是否能比只给科或属更可靠地预报蛋壳底色。本轮先检验实物材料能否支持这项比较。正式中心按新方法、蛋壳、卵壳、鸟卵、底色、eggshell、maculation 和两个 Dryad 标识查重，新方法命中 0。核对先前羽区、照片光谱与物品典型色档案的技术回执；仅用公开鸟种名录标记曾覆盖的身份，封存题未打开。没有新增 Qwen 推理。

## 三份文献实际给出了什么

|研究|测量对象及单位|能用于哪项核对|
|---|---|---|
|Nagy 等，西古北界 521 种|根据区域鸟类志的描述和彩版，把蛋色分为蓝、棕、白。原表实际色列为 Egg_colour。蓝 142、棕 70、白 308，Sylvia leucomelaena 为 NA。论文另分析有无斑点，公开 CSV 没有该字段、逐种取样点或窝号。|得到书表类别。beige-white 在论文中也计入浅色类别，带斑蛋的底色与图版整体颜色不能逐行分离。|
|Hanley 等，636 种|四馆 5,604 枚蛋，避开斑点，在两端和赤道各测两次。原研究报告 33,624 次测量，排除 29 条异常，依次按蛋、窝、种平均。此次取得的工作区 avg_species 是 300–700 nm、每 1 nm 一值的 636 条种均谱。|原始归档可查的是每种每波长的均值。缺逐标本、窝号和年份，不能复算种内方差。Tring 与其他馆的测量角度不同。|
|Cassey 等，Tring 251 种|直接测壳底色，另将斑点覆盖分 0、1、2。原论文附图 S1 的物种名有红蓝图例，表示长波或中波峰段。附表 S1 是系统发育相关参数。|从原版矢量图抽取 251 个物种对应的峰段，221 个长波、30 个中波。图例不直接给出人眼所见的白、蓝或棕。标本年代横跨 1825–2002 年，馆藏褪色和保存差异仍需考虑。|

[Nagy 原始数据](https://doi.org/10.5061/dryad.8kprr4xmq) · [图版及斑点编码方法](https://doi.org/10.1007/s00114-024-01899-4) · [Hanley 原始光谱](https://doi.org/10.5061/dryad.2q3r2) · [作者的取样补充方法](https://www.tomasgrim.com/downloadfile2/101-hanley-et-al-biol-lett-2015-pdf) · [Cassey 原文与附图](https://doi.org/10.1371/journal.pone.0012054)

## 物种身份是否足以检验目标

在 520 个有色标的书表物种中，422 个与本次冻结的 eBird 学名精确匹配；其余保留旧名和分类未核原因。匹配物种中可组成至少一对不同书表色的有 24 科，限制同属后为 17 科（每科最多计一对）。这只是描述书表自身。词面筛查有 105 项命中可能的色彩线索；公开 CUB 羽区名录和有色标书表有 18 个相同学名。旧题暴露、词形和分类异名均有逐项标记；部分名录没有覆盖不能用来证明独立性。

反射谱的列名是 sp1 到 sp636。作者 README 给出五个明确对应：sp216 Falco peregrinus、sp222 Fulmarus glacialis、sp467 Podiceps cristatus、sp586 Tinamus major、sp603 Turdus migratorius。用学名精确联结，前三种进入书表，三者分属不同科，书表均记白。其余 631 条保留原编号。即使把五个实名视为足量、可靠的底色测量，也配不出一对同科异色鸟。游隼在书表记白，论文却使用它的有色素实测谱；颜料实例、回忆色名、种均反射率的证据不能互换。本轮未强制给五条谱指定英语色名。主检验严格准入 **0/24** 个独立家族。用这些文件无法估计 Qwen 的物种身份优势。

## 按科留出的辅助预测

另检验附图中的鸟视觉峰段能否帮助预测书表是否记蓝。先按科名哈希切分，再在发现物种估计每个峰段的书表蓝色率，使用加一平滑。留出比较同一预测器输入本种峰段或其他同属（不足则同科）鸟的峰段，以及全局常数。损失为 Brier 平方误差，先按科平均，再对整科配对重抽 5,000 次。两个方向的平均增益与各自的 95% 区间都须过门，并至少有 24 个可比留出科。

附图与书表有 21 个同学名同有记录的物种，当前分类可核合 19 个。发现 14 种、10 科，留出 5 种、4 科。4 个留出物种有近类可比，仅属 3 科。相对近类平均改善 {p['metrics']['near_matched']['mean']:.3f}，95% 区间 [{p['metrics']['near_matched']['ci'][0]:.3f}, {p['metrics']['near_matched']['ci'][1]:.3f}]；在相同子集相对常数改善 {p['metrics']['global_matched']['mean']:.3f}。这组数据不足以裁定物种优势。喜鹊 Pica pica 的书表记蓝，附图标长波；本种预测书表蓝的概率约 0.214，比其近类预测还低。鸦属的 Corvus splendens 两份资料方向相合。只比较同属的辅助子集只有两种、两科。Tring 提供了 Hanley 数据中约 31% 的蛋，同时也是 Cassey 的测量馆；没有逐标本键，不能将这两次仪器研究视为已确认无重合的独立重复。图版原始标本来源亦无法逐行排重。

## 原值和下一阶段

两个主要数据文件从公开 Zenodo 保存本取回，逐件与 Dryad 提供的校验码相符。2024 版鸟志 README 的文件字节未取到，文件校验码、在线方法、原 CSV 字段和缺件原因均已保留。本轮以标准观察者和 D50 在共同的 400–700 nm 区间按波长积分，并用该区间内的理想白面归一化，得到展示用三维 Lab 坐标。计算不外推光谱，不包含紫外视觉，也未据此创建人类色名。本地回放保留全部 636×401 = {q['verified_points']:,} 个仪器均值，从 R 工作区大端浮点字节独立复核。原题、Qwen token 与神经元原值显示“无”。浏览器按 Fulmarus glacialis、Northern Fulmar 和 sp222 访问同一条种均谱，500 nm 反射率 {b['reference']['raw']:.6f}%，核验了切换波长、点选及无谱物种。

下一步集中核对后续作者数据能否提供逐物种、逐窝的原始键。Wisocki 等公开了使用相关蛋色资料的数据包。{note}若是同一批测量，可用于恢复身份，但不能增加独立仪器来源数。应先核验共享个体、光谱值和取样方式，再决定能否使用真正独立且给出底色色名的参照，区分物种与近类；匿名列的排序或颜色外观不足以恢复学名。[后续作者数据](https://doi.org/10.6084/m9.figshare.9745109) · [逐项检索与光谱 3D](物品原值-3D.html) · [逐项实物观测](case_results.jsonl)
"""
    (OUT/'研究结果.md').write_text(text,encoding='utf8')

def archive(token):
    report()
    roles=common_roles()|{n:'evidence' for n in ['source-files.json','book.csv','spectra.zip','plos-phylogeny.pdf','proxy.json','wavelengths.json','successor-inventory.json']}
    for n in ['eggshell_successor_inventory.py','close_eggshell_source.py']:
        shutil.copyfile(Path(__file__).with_name(n),OUT/n);roles[n]='reproducibility'
    for n in ['CIE_xyz_1931_2deg.csv','CIE_std_illum_D50.csv']:
        roles[n]='reproducibility'
    publish(OUT,WHY,roles,['eggshell_source_audit.py','eggshell_sources.py','eggshell_figure.py','eggshell_score.py','eggshell_review.py','eggshell_view.py','eggshell_view.html','test_eggshell_view.cjs','build_object_colour_index.py'],token)

def complete():
    for name in ['Northern Fulmar','sp222','Fulmarus glacialis']:
        out=StringIO()
        with redirect_stdout(out):lookup(name)
        hits=[json.loads(x) for x in out.getvalue().splitlines() if TITLE in x]
        assert len(hits)==1 and hits[0]['case']=='Fulmarus glacialis' and hits[0]['model_measured'] is False
    finish(OUT,OUT,3228,TITLE,PAGE)
    # ZIP and original numeric readback have been archived. Remove this run's extracted duplicate only.
    import zipfile
    p=OUT/'local-reflectance.RData'
    if p.is_file():
        with zipfile.ZipFile(OUT/'spectra.zip') as z:assert p.read_bytes()==z.read('reflectance_data.RData')
        assert p.resolve().parent==OUT.resolve()
        size=p.stat().st_size;p.unlink();print('Released duplicate R workspace bytes:',size,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='complete':complete()
