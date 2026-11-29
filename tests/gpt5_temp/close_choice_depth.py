from research_memo import append_note
from pathlib import Path
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
import json
import sys
from zoneinfo import ZoneInfo
from close_dual_name_colour import archive,finish
from flower_choice_depth import OUT,ROOT,read
from flower_choice_depth_review import PAGE,SUMMARY

w=Path(sys.argv[2]).resolve(strict=True)
if sys.argv[1]=='archive':
    assert not read(w/'browser.json')['errors'] and read(w/'validation.json')['endpoint_bitwise']==196
    archive(w,OUT,{PAGE:'derived',SUMMARY:'derived','研究结果.md':'derived','browser.json':'reproducibility',
        'validation.json':'reproducibility','lookup.json':'derived','view-check.json':'reproducibility'},
        ['flower_choice_depth_review.py','flower_choice_depth_view.html','test_choice_depth.cjs','build_object_colour_index.py'])
elif sys.argv[1]=='finish':
    from build_object_colour_index import lookup
    name='Vangueria vestita'
    output=StringIO()
    with redirect_stdout(output):
        lookup(name)
    hits=[json.loads(line) for line in output.getvalue().splitlines() if w.name in line]
    rows=[r for r in hits if r.get('kind')=='答案位置逐层残差与真实颜色选词']
    assert len(rows)==2 and len({r['case'] for r in rows})==2
    finish(OUT,w,3187,'真实花色与模型选词：正确和错误答案何时持续领先',PAGE)
    verified=read(OUT/'closeout.json')
    stamp=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M')
    heading='### Phase 3187 系统总结与实物查找'
    note=f"\n{heading} [{stamp}]\n\n研究总索引按 {name} 查到本轮两道真实原题，可直接定位其三维回放。查重索引能找回同一运行。新增 24 个 BF16 原场分片，共 79,278,080 个原生值，末层两个边界的 2,007,040 个值复用父运行。全部 {verified['artifacts']} 个文件均独立读回核对哈希；本地文件可按中心清单复核。浏览器验证文件指纹错误时提示缺测，验证在两套原场分片间切换时色标锁定，首末坐标与独立读取的原值一致。研究数据分片全数继续保留；仅处理本轮已空的浏览器与运行器临时目录，释放的数据文件字节数为 0。\n\n[实物颜色与模型电路的系统总结](../../../{(w/SUMMARY).relative_to(ROOT).as_posix()})\n"
    append_note(note, heading)
    print('Physical-name lookup returned two verified replay links. Updated the GPT5 research memo.')
else:
    raise ValueError('archive or finish')
