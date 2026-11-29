from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from close_flower_name_path import archive,memo
from close_dual_name_colour import finish
from dual_name_identity_colour import read,file_sha
from vaw_state_colour import OUT

def run():
    action=sys.argv[1];w=Path(sys.argv[2]).resolve(strict=True)
    veg=action.startswith('veg-');tissue=action.startswith('tissue-')
    dest=(OUT.parent/'carrot_tissue_colour_v1' if tissue else OUT.parent/'vegetable_process_colour_v1' if veg else OUT)
    if action.endswith('archive'):
        assert not read(w/'browser.json')['errors']
        review='carrot_tissue_review.py' if tissue else 'vegetable_process_review.py' if veg else 'vaw_state_review.py'
        src='carrot_tissue_colour.py' if tissue else 'vegetable_process_colour.py' if veg else 'vaw_state_colour.py'
        extras={'物品原值-3D.html':'derived','研究结果.md':'derived','browser.json':'reproducibility','view-check.json':'reproducibility','lookup.json':'derived','validation.json':'reproducibility'}
        if tissue:extras.update({'source-retry.json':'reproducibility','物品颜色与选词电路-阶段总结.md':'derived'})
        archive(w,dest,extras,[review,src,'vaw_colour_polarity.py','fresh_identity_view.py','fresh_identity_view.html','test_fresh_identity.cjs'])
    else:
        finish(dest,w,'3179.1' if tissue else 3179 if veg else 3178,'鲜冻起点和内外组织：胡萝卜加热明度反转的独立文献复核' if tissue else '烹调状态与实物色度：处理条件、测量部位和词义边界' if veg else '同一常见物名的状态与颜色：逐实例标注和异图复核','物品原值-3D.html')
if __name__=='__main__':run()
