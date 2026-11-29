"""Publish the frozen ANWC study, verify every file, then append its single memo."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys

from close_sibling_capacity import common_roles, finish, publish
from build_object_colour_index import lookup
from egg_clutch_identity import OUT, TITLE, WHY, read
from egg_clutch_view import PAGE


def report():
    c = read(OUT/'conclusion.json')
    q = read(OUT/'validation.json')
    b = read(OUT/'browser.json')
    assert c['model_runs'] == q['qwen'] == c['strict_qwen_pairs'] == 0
    assert b['errors'] == [] and b['cases'] == q['cases']
    rows = read(OUT/'comparisons.json')
    example = next(r for r in rows if r['lot']=='E10131')
    stats = c['stats']['confirm']
    table = ['|留出窝的对照|窝 / 物种 / 科|本种误差|近类误差|改善与 95% 区间|本种较准|',
             '|---|---|---:|---:|---|---:|']
    for key,label in [('overall','全部配平'),('genus','只与同属其他种比较'),('family_only','缺同属、改用同科'),('geo_matched','两供体距离比至多 2')]:
        s = stats[key]
        table.append(f"|{label}|{s['lots']} / {s['taxa']} / {s['families']}|{s['own_rmse']:.2f}|{s['near_rmse']:.2f}|{s['improvement']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]|{s['wins']}/{s['lots']}|")
    parts = '\n'.join(table)
    txt = f"""# {TITLE}

只知道一种鸟此前一窝蛋的壳色，能否比看它的近亲更准确地猜另一产地的新窝？这个问题要先在真实标本上成立，才有依据用鸟名测试 Qwen 的物种颜色记忆。前一阶段取得了种均光谱，现阶段首次用可与标本目录逐项核对的窝号，检验同种跨窝的误差。正式中心同方法查重为零，沿用既有门槛。

## 材料和预测方法

作者研究报告纳入 269 种、568 窝澳大利亚鸣禽，主要来自同一国家馆藏。公开的 SM1 表有 581 个不同窝号，不能把它与论文筛选后的样本数混用。直接用光谱文件中的窝号、蛋字母和重复号与标本表联结。672 份原文件，每条含 2,048 个检测点，来自 112 窝的 224 枚蛋。每枚有三次采样，作者描述在尖端、赤道和底部避开重斑。先在 400–700 nm 每隔 1 nm 插值，在蛋内平均，再对窝内各蛋等权。Excel 的 1,801 条摄影记录另有 {c['rgb_rows']:,} 条具完整剔斑底色 RGB；整蛋人工命名还会受斑点影响。摄影行没有对应标本号，保留原表行号。即使所属物种只有一条可能的登记窝，也没有逐蛋联结保证。[作者研究与取样方法](https://academic.oup.com/evolut/article/75/12/3132/6728471) · [原始表格](https://doi.org/10.5061/dryad.nvx0k6drf) · [逐枚光谱和照片目录出处](https://doi.org/10.5281/zenodo.5542684)

94 窝能核对物种、作者科名、地点和底色谱，覆盖 77 种、19 科。在看结果前冻结每个种的一处参照地点，剩余产地留出。物种即使在确认科内仍有一处实测作参照，这里检验跨地点的可重复性。给同一留出窝各选一个本种供体和一个优先同属、缺时同科的供体，两者距目标至少 10 km，尽量使距离相近。算出 301 个波长上百分比误差的均方根。从近类误差减去本种误差，正值表示具体物种带来改善。每科内先给物种等权，再给各科等权；按科配对重抽 5,000 次。缺位置和无法配平的样本可逐项复查。现有单馆数据不足以检验跨馆泛化。

## 留出结果

{parts}

确认组一共只有五科，预定门是 24 科。只和同属物种比较时，四科中本种优势的区间跨零。获益主要出现在可用对手仅为同科其他属的子集。统计区间受科数少限制。蜜鸟科的一对固定物种两个方向都认对，王鹟科的一对只认对一侧。发现侧只有一个可比科，不能据其重抽样估计推广精度。

反例 E10131 的物种为 Myiagra rubecula，本种另一窝 E08380 的误差 {example['own_rmse']:.2f}，同属 Myiagra inquieta 的 E08691 误差 {example['near_rmse']:.2f}；两供体距离分别约 {example['own_km']:.0f} 和 {example['rival_km']:.0f} km。相反，在 E09946 上本种的误差为 11.54，同属对照为 39.52。本种和同属都出现过明显失误。仪器最后一列虽标为 Transmittance，作者报告的几何为壳表反射测量。独立复算 33,712 个逐窝谱值，最大绝对差 {q['max_error']:.2g}。每条谱内，作者百分比对 100×(样品−暗)/（参考−暗）的绝对偏差中位数，再跨谱取中位数为 {q['calibration_median']:.4f} 个百分点。{q['above_100']}/672 条至少一个波长超过 100%，已按原值保留；绝对强度解读需考虑采样角度、参考和保存状况。事后固定供体，把每条谱除以自身均值再比较形状，E10131 的本种优势仍为负。该复核不改变冻结指标，也没有独立辨认所见色名。

## 能否启动模型测试

两物种各有独立地点测量的同科配对，按每科最多一对只有两科。对照材料还缺可靠的人类底色典型命名，严格准入为 0/24。Qwen 新前向、梯度归因及神经元干预均为零。这里检验了参照能否区分身份，不能用仪器数值确定模型的颜色记忆。仅查公开照片 ZIP 目录和 SM1 身份键，同一科有两个物种各有两处具名摄影地点的最多 {q['eligible_photo_families_upper']} 科；放宽为只需每种有两个不同窝，仍仅 {q['ignoring_site_photo_families_upper']} 科。此上界限于本版可联结的已知科名和已列图片。无需为满足原门下载整包照片。

3D 提供两种独立读数。逐窝图显示对 400–700 nm 用 D50 和标准观察者函数换算的 Lab 坐标，相机图保留原始底色 RGB。浏览器逐项检索了标本、物种和摄影行，点选、换波长及缺测提示通过。E10131 在 500 nm 的窝均实测值为 {b['reference']['value']:.6f}%。[逐窝与逐行原值](物品原值-3D.html) · [原始记录与缺件](case_results.jsonl)

下一步回到无档案物名的模型机制。先查正式中心的绿灰干预、128 个随机组和已有神经元社区分析，查验同一快照的发现资料中是否保存了逐预测位置的全单元、带符号归因。若资料允许，对每个预测事件计数单元共同入选的频率，扣除高频单元碰巧相遇的基线，对不同物名家族的复现作检验。优先问模型实际上是否用同一组单元输出颜色词，再独立研究物种记忆。无原场或无新家族时保留缺件，已作过的随机激活读出不重跑。物体记忆原有的 24 对准入门继续适用。
"""
    (OUT/'研究结果.md').write_text(txt,encoding='utf8')


def archive(token):
    report()
    roles = common_roles()
    for name in ['EvocolData.xlsx','SuppMattEvoCol.xlsx','cleaned-ttt-spec-files.zip','companion-readme.txt',
                 'sources.json','spectra-source.json','photo-directory.json','scans.jsonl','comparisons.json',
                 'CIE_xyz_1931_2deg.csv','CIE_std_illum_D50.csv']:
        roles[name] = 'evidence'
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    roles[Path(__file__).name] = 'reproducibility'
    publish(OUT,WHY,roles,['egg_clutch_identity.py','egg_clutch_tables.py','egg_clutch_score.py',
                            'egg_clutch_review.py','egg_clutch_view.py','egg_clutch_view.html',
                            'test_egg_clutch_view.cjs','eggshell_sources.py','build_object_colour_index.py'],token)


def complete():
    for name, target in [('E10131','lot-E10131'),('Myiagra rubecula','lot-E10131'),('photo-row-2','photo-row-2')]:
        buf = StringIO()
        with redirect_stdout(buf):
            lookup(name)
        hits = [json.loads(line) for line in buf.getvalue().splitlines() if TITLE in line]
        assert any(h['case']==target and h['model_measured'] is False for h in hits)
    finish(OUT,OUT,3229,TITLE,PAGE)
    import hashlib, struct
    spectrum = OUT/'cleaned-ttt-spec-files.zip'
    tail = OUT/'local-tail-cleaned-ttt-spec-files.zip.bin'
    photos = OUT/'local-tail-EvoEggPhotos.zip.bin'
    if tail.exists():
        with spectrum.open('rb') as f:
            f.seek(-65536,2)
            assert f.read()==tail.read_bytes()
        assert tail.resolve().parent==OUT.resolve()
        tail.unlink()
    if photos.exists():
        blob=photos.read_bytes()
        end=blob.rindex(b'PK\x05\x06')
        size=struct.unpack_from('<I',blob,end+12)[0]
        assert hashlib.sha256(blob[end-size:end]).hexdigest()==read(OUT/'photo-directory.json')['central_directory_sha']
        assert photos.resolve().parent==OUT.resolve()
        photos.unlink()


if __name__ == '__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        complete()
