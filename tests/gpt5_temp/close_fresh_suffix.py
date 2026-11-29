from research_memo import append_note
from pathlib import Path
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp')]
from fresh_suffix_pairs import D,read,file_sha
from fresh_identity_view import PAGE
from close_dual_name_colour import finish
from close_flower_name_path import archive

work=Path(sys.argv[2]).resolve(strict=True)
if sys.argv[1]=='archive':
    check=read(work/'browser.json')
    assert not check['errors'] and check['testedModes']==4 and check['empty']
    archive(work,D,{PAGE:'derived','lookup.json':'derived','研究结果.md':'derived','browser.json':'reproducibility',
        'validation.json':'reproducibility','view-check.json':'reproducibility'},
        ['fresh_suffix_review.py','fresh_identity_view.py','fresh_identity_view.html','test_suffix_modes.cjs','build_object_colour_index.py'])
elif sys.argv[1]=='finish':
    finish(D,work,3184,'新属花色配对：相同后继位置保留名称信息，能否预报正确色词',PAGE)
    date=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M')
    note=f"""\n### Phase 3184 逐题复核 [{date}]

中心查重接口 6 次查询及 3 份原始回执核验。fresh_suffix_pairs.py freeze 冻结后以 run_routine_test.py 启动本地单卡原生 BF16。fresh_suffix_review.py 核对 196 道原题与实际输入的 token、完整生成与 301,056 个分源通道，将各题三个 O 投影用 float64 复算共 588 次。名字后两个单 token 的 z 与 pV 在所存精度最大误差为 0。3D 可切四种原值、点击和查找；冻结未运行的 192 道均标缺测。test_suffix_modes.cjs 在本机无头浏览器核过四种值和封存、空状态。正式研究记录保存 32 个新属对在两种问法上的异色行为门，缺少逐边干预的原因一并登记，研究仍待独立科学审核。统计区间是本次有目的选入并按属名对重采样的组内区间；未把问法当独立样本。中心归档之外的部署按用户的手动更新安排。运行器的清理清单释放 0 字节，保留原始可复算字段。\n"""
    append_note(note, '### Phase 3184 逐题复核')
