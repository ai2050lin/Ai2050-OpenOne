import gzip
import json
import shutil
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path

from close_sibling_capacity import common_roles, publish, finish
from normed_object_names import OUT, TITLE, WHY, read, save, lines
from things_names_review import PAGE, ARCHIVED
from build_object_colour_index import lookup


def review():
    rows = lines(OUT/'case_results.jsonl')
    by_id = {r['case_id']: r for r in rows}
    counts = read(OUT/'conclusion.json')
    browser = read(OUT/'browser.json')
    bounds = read(OUT/'sensitivity.json')['bounds']
    groups = defaultdict(set)
    for r in rows:
        if not r['reasons']:
            groups[r['parent']].add(r['colour'])
    assert len(by_id) == len(rows) == browser['materials'] == counts['concepts']
    assert sum(r['total_votes'] for r in rows) == counts['votes'] == 461689
    assert all(not r['model_measured'] for r in rows)
    assert sum(len(colors) >= 2 for colors in groups.values()) == counts['parent_counts']['single_or_more'] == 0
    assert all(not v for v in read(OUT/'pairs.json').values())
    glove = by_id['baseball_glove']
    assert (glove['canonical']['votes'],glove['aliases'][0]['votes']) == (139,76)
    assert len([r for r in rows if r['corroborated']]) == 25
    save(OUT/'validation.json',dict(identities=len(rows),votes=counts['votes'],parents_with_two_colours=0,
         corroborated_references_before_other_gates=25,native_case_click=browser['click']))
    text = f"""# {TITLE}

同一件实物在人们口中确有两种叫法，两种叫法还能带出同一个典型色吗？本轮先检验材料。以 THINGSplus 的逐图自由命名核对身份，再独立查人类典型色资料。对照物必须在同一直接上位类内且参照色不同，这样只按类别猜色至多答对一端。此轮运行于 CPU，新增模型推理为 0。[THINGSplus 原始研究](https://doi.org/10.3758/s13428-023-02110-8) · [作者材料](https://osf.io/jum2f/)

冻结标准要求两种名字各有至少五票、来自三张不同图、占本概念有效自由命名至少 10%。逐一核对作者的词义编号、WordNet 同义关系与名称歧义。典型色按独立调查和一致率取证；有冲突时单列。人们给照片命名和调查中人们回忆典型颜色，是两类不同观测。

核对 {len(rows):,} 个物品概念、25,739 条有可用自由命名的图片记录、461,689 票。1,854 行缺命名；368 行的票数与按逗号拆出的词条个数不符，保留缺件数。1,780 个概念的主名过使用频率门，28 个概念另有一个过初筛的词形。能同时满足身份条件和至少一份明确强颜色参照的只剩棒球手套。19 张图上 baseball glove 获 139 票，baseball mitt 获 76 票。CoDa 中棕色占 78.33%，缺第二份强颜色参照。两者均属既有物名，此轮增加的是独立的人类命名证据。单来源与多来源均为 0 个可用独立物对，原定进入路径实验的门为 24 对。

出租车有人叫 taxi，也有人只说 car；后者可指多种车。有人将 zucchini 称为 cucumber，两者在材料中是不同物品。goldfish 有橙色和红色两种相冲突的强参照。28 个机器初筛概念中还可见 kebab/kabob 近似拼写和 catapult/trebuchet 的上下位问题，不能直接算成已核实的异名。25 个概念有两个或以上一致的强颜色参照，在本轮双名及其他条件下均未留下。

## 缺失记录能否改变结论

冻结评分后另算宽松上界。将每张解析不一致的图片上全部声明票数分别给予每个候选词，使每个候选都得到最大可能的帮助，仍为 0 个合格物对。进一步免去命名频数及跨图阈值，其他词义、上位类及调查库范围固定，单来源最多有 {bounds['unlimited_naming']['1']['endpoints']} 个端点，多来源最多 {bounds['unlimited_naming']['2']['endpoints']} 个端点，同一上位类中仍凑不出一对异色。这个上界只适用于已核对的词表与调查。重新搜集同一套词的命名次数不能单独补齐参照。

下一步优先核对已见证双名的候选有没有同一部位、可区分类内身份的第二份颜色观测。照片中这个实例是什么颜色、多个标注库是否共用同一张图、人们认为这个物类通常是什么颜色，分别登记。身份与参照都能支撑未见物对后，才使用原行为门比较提问前写入与提问后回读。

本轮页面可浏览全部物名，94 个概念可按词形连接到上轮原题。浏览器复核了异名检索、缺数据状态，以及归档原题的 B39 块后坐标原值。上轮 766 道题的回放独立保留，本轮所有物项均标为无新模型测量。来源文件名、公开链接和哈希随包存档。只归档衍生计数、可复算代码和既有原题回放。

[逐项命名、色参照和旧题 3D](物品原值-3D.html) · [逐项结果](case_results.jsonl)
"""
    (OUT/'研究结果.md').write_text(text, encoding='utf8')


def archive(token):
    review()
    roles = common_roles() | {'source-files.json':'reproducibility','pairs.json':'evidence',
        'sensitivity.json':'evidence', ARCHIVED:'derived'}
    for name in ('close_things_names.py','research_memo.py'):
        shutil.copyfile(Path(__file__).with_name(name), OUT/name)
        roles[name] = 'reproducibility'
    publish(OUT, WHY, roles, ['normed_object_names.py','things_names_source.py','things_names_score.py',
        'things_names_bounds.py','things_names_review.py','test_things_names.cjs','build_object_colour_index.py',
        'within_class_colour.py'],token)


def complete():
    for name, identity in [('baseball mitt','baseball_glove'),('taxi','taxi')]:
        buf = StringIO()
        with redirect_stdout(buf):
            lookup(name)
        hits = [json.loads(line) for line in buf.getvalue().splitlines() if TITLE in line]
        assert {r['case'] for r in hits} == {identity}
        assert all(r['model_measured'] is False and Path(r['replay'].split('#')[0]).is_file() for r in hits)
    finish(OUT, OUT, 3225, TITLE, PAGE)
    hashes = read(OUT/'protocol.json')['analysis']['selection']['local_projection_sha']
    for name in ('local-object-ids.jsonl.gz','local-image-labels.jsonl.gz'):
        p = OUT/name
        if p.is_file():
            assert p.resolve().parent == OUT.resolve()
            with gzip.open(p,'rb') as fp:
                assert sha256(fp.read()).hexdigest() == hashes[name]
            size = p.stat().st_size
            p.unlink()
            print('Removed verified reproducible source projection',name,size,flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'archive':
        archive(sys.argv[2])
    elif sys.argv[1] == 'memo':
        complete()
