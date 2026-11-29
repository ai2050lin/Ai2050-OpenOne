"""Complete the two registered source audits and retain the failed first run."""
from research_memo import append_note
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from close_dual_name_colour import finish
from close_flower_name_path import archive
from readback_produce_state import verify
from real_state_source_match import Client, DEST, PAGE, read, save

mode, action = sys.argv[1:3]
base = ROOT/'tests/gpt5/result/routine-work'
work = base/('run-jjdg1eeb' if mode == 'henna' else 'run-mx_6zfwe')
folder = DEST[mode]
if action == 'failed':
    failed = base/'run-rhc3oppl'
    local = read(failed/'server-receipt.json')
    client = Client(token_file=sys.argv[3])
    ack = client.request('/runs/'+local['run_id']+'/receipt?verify=true')
    assert ack['receipt_sha256'] == local['receipt_sha256'] and ack['missing_core_roles']
    objects = {a['name']:verify(client,failed,a) for a in ack['artifacts']}
    save(folder/'failed-readback.json',dict(run=ack['run_id'],objects=objects,missing=ack['missing_core_roles'],receipt=ack['receipt_sha256']))
elif action == 'archive':
    test = read(work/'browser.json')
    assert test['empty'] and not test['errors'] and test['n'] == read(work/'validation.json')['records']
    extras = {PAGE:'derived','研究结果.md':'derived','browser.json':'reproducibility','view-check.json':'reproducibility','lookup.json':'derived','validation.json':'reproducibility'}
    scripts = ['real_state_source_review.py','fresh_identity_view.py','fresh_identity_view.html','test_fresh_identity.cjs']
    # The review imports the parsing module. Copy this run's own frozen version.
    import shutil
    shutil.copyfile(work/'test.py',work/'real_state_source_match.py')
    extras['real_state_source_match.py'] = 'reproducibility'
    scripts += ['cgn_produce_colours.py']
    if mode == 'henna':
        extras['provenance-corrected.json'] = 'evidence'
    if mode == 'fruit':
        shutil.copyfile(folder/'failed-readback.json',work/'failed-readback.json')
        extras['failed-readback.json'] = 'reproducibility'
        import re
        summary = '实物颜色与选词电路-系统总结.md'
        body = (folder/summary).read_text('utf8')
        body = re.sub(r'\]\(\.\./([^)]*)\)',lambda m: '](../../'+m.group(1)+')',body)
        (work/summary).write_text(body,encoding='utf8')
        extras[summary] = 'derived'
    archive(work,folder,extras,scripts)
elif action == 'memo':
    num,title = (3181,'两批指甲花叶在同种试液中的出版色词及来源独立性') if mode == 'henna' else (3182,'真实品系的幼熟果色、开花采收天数及观色日期缺口')
    finish(folder,work,num,title,PAGE)
    if mode == 'fruit':
        from datetime import datetime
        from zoneinfo import ZoneInfo
        stamp = datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M')
        tag = '### Phase 3182 累计证据与研究主线'
        body = f"""

{tag} [{stamp}]

有花色字段的植物为 119,522 种；有色标注的照片有 957,685 个实例。1,569 种留出植物上按同属资料猜色为 69.47%，只猜最常见色为 38.56%。在 150,372 个留出照片实例上，Qwen 只读物名的命中份额为 34.89%，按相同物类的训练色频猜为 48.40%。实物身份、部位、阶段和光照共同限制实际颜色在人类色词上的分布。

原模型中 B39 绿、灰各 32 单元、共用 12 个，可在 39 个常见物类的受检原题上改变选词，78/78 题可恢复。单元写入为 W_down[:,i] × SiLU(G_i) × U_i。只读这 52 个不同单元仍未胜过冻结门要求的随机组数。B29/H14 只在一个颜色和问法条件通过既有分源干预门；B28/H21 的真实档案选源和 B26/H36 的人工资料选源属于另外的问题。下一阶段应查清名字在哪个位置被读、是否通过后续位置转存，再检验具体写入怎样改变 B39 的 G、U 以及竞争色词，控制剂量和格式漂移。能在未见物类上预报干预方向才计入扩大后的机制覆盖。

另查到一个有直接采收日和色阶的外部温室研究。同一 Moneymaker 品种开花后约 42、50 和 53 天分别取成熟绿、橙和红熟的果样。该批样品的选择使用年龄及阶段，只作为后续有明确时间起点的材料线索。实物研究论文与 CGN 库不共享果实身份。[采样方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC6798084/)

运行 real_state_source_match.py、real_state_source_review.py、test_fresh_identity.cjs、close_real_state_source.py 并以 build_object_colour_index.py lookup 核对两项检索。核对出版原表时已更正木槿原液 pH 初录。逐项保留原值、未过门和中心失败运行日志，清理限于此次空临时目录。

[累计报告和随题回放](../../../tests/gpt5/result/fruit_observation_time_v1/实物颜色与选词电路-系统总结.md)
"""
        append_note(body, tag)
