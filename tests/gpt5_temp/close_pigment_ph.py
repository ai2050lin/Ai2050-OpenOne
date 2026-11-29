from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from close_flower_name_path import archive
from close_dual_name_colour import finish
from pigment_ph_qwen import OUT,read
from pigment_ph_review import PAGE

if __name__=='__main__':
    work=Path(sys.argv[2]).resolve(strict=True)
    if sys.argv[1]=='archive':
        browser=read(work/'browser.json')
        assert not browser['errors'] and browser['scale_locked'] and browser['verified_native_mlp_width']==17408
        archive(work,OUT,{PAGE:'derived','研究结果.md':'derived','browser.json':'reproducibility','view-check.json':'reproducibility','lookup.json':'derived'},
                ['pigment_ph_qwen.py','pigment_ph_review.py','fresh_flower_review.html','test_fresh_flower_review.cjs'])
    else:finish(OUT,work,3180,'真实提取液的六档试液状态与 Qwen 选词：物名和数值单线索对照',PAGE)
