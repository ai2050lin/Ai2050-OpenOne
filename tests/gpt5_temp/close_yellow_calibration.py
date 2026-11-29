"""Publish, verify retrieval by name, and commit the calibration to project memory."""
from research_memo import append_note
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import common_roles, publish, finish, PAGE
from unaided_yellow_calibration import OUT, WHY, ROOT, read, file_sha
from build_object_colour_index import lookup

if sys.argv[1]=='archive':
    b=read(OUT/'browser.json')
    assert b['cases']==424 and b['checked']==8 and b['ratingsCases']==11 and b['missing'] and not b['errors']
    roles=common_roles()
    for n in ['source.json','CoDa-LICENSE.txt','coda-method.txt','masked.jsonl','code_yellow_masked.py']:
        roles[n]='reproducibility'
    for n in ['anonymous-ratings.json','semantic-codes.jsonl','families.json']:
        roles[n]='evidence'
    roles['view-labels.json']='derived'
    roles.update(dict.fromkeys(read(OUT/'view-check.json')['parts'],'derived'))
    shutil.copyfile(Path(__file__).with_name('code_yellow_masked.py'),OUT/'code_yellow_masked.py')
    publish(OUT,WHY,roles,['unaided_yellow_calibration.py','unaided_yellow_rating_score.py','unaided_yellow_calibration_review.py',
            'build_object_colour_index.py','test_unaided_factorial_view.cjs'],sys.argv[2])
elif sys.argv[1]=='memo':
    for name in {r['name'] for r in read(OUT/'lookup.json')}:
        buf=StringIO()
        with redirect_stdout(buf):lookup(name)
        matches=[json.loads(t) for t in buf.getvalue().splitlines() if '无档案黄色误报与逐人评分复核' in t]
        assert len({r['case'] for r in matches})==8
    finish(OUT,OUT,3202,'无档案颜色误报的逐人评分和原答遮蔽复读',PAGE)
    # Only remove the unfiltered download after the anonymized reproduction data are verified.
    src=OUT/'ratings-source.jsonl'
    if src.exists():
        assert src.resolve().parent==OUT.resolve() and file_sha(src)==read(OUT/'source.json')['files'][src.name]['sha256']
        assert file_sha(OUT/'anonymous-ratings.json')==read(OUT/'readback.json')['anonymous-ratings.json']
        size=src.stat().st_size;src.unlink();print('Removed reconstructible public download bytes',size)
        note=(f'\nPhase 3202 清理记录。逐件校验后清理可从作者固定版本取回的未筛选公开下载 ratings-source.jsonl，'
              f'释放 {size:,} 字节。用于复算的匿名逐项评分、来源哈希与许可已保留。\n')
        append_note(note, 'Phase 3202 清理记录。')
    print('Verified all 53 names, receipts, native replays, and the GPT5 research memo.')
