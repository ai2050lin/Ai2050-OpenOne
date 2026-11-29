"""Materialize the single analyst's masked reading before joining answers to names."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/gpt5'))
from unaided_yellow_calibration import OUT, lines, write_lines, digest

groups={
    'basic':[1,3,5,10,12,13,15,17,18,20,21,23,24,28,29,31,37,38,40,42,45,48,49,54,57,61,68,75,78,82,85,87,90,93,94,95,99],
    'fine':[0,2,11,14,27,34,39,41,43,44,46,53,55,56,59,62,74,79,80,84,88,89,96,98,100,104],
    'multiple':[4,6,9,16,22,25,47,50,51,52,58,60,63,64,67,69,70,71,72,81,83,91,97,101,102,103,105],
    'statement':[30],
    'unresolved':[19,76,77,86],
    'truncated':[7,8,26,32,33,35,36,65,66,73,92,106]}
chinese={1,4,9,10,11,12,15,17,20,21,23,25,26,28,30,35,36,37,39,42,43,45,47,48,49,50,54,55,56,59,60,62,64,68,70,71,78,79,80,84,85,92,98,102,103,105}
mentions={4,13,16,18,25,28,33,35,36,49,56,58,60,63,65,67,72,73,78,89,92,98,100,101,102,103,106}
asserted={13,18,28,49,56,78}
rows=lines(OUT/'masked.jsonl')
assert set(k for r in rows for k in r)=={'key','output','eos'}
assert len(rows)==sum(len(ix) for ix in groups.values())==107
kinds={i:k for k,indices in groups.items() for i in indices}
assert set(kinds)==set(range(len(rows)))
out=[]
for i,r in enumerate(rows):
    assert r['key']==digest([3202,r['output'],r['eos']])[:16] and (kinds[i]=='truncated')!=r['eos']
    out.append(dict(key=r['key'],kind=kinds[i],language='Chinese' if i in chinese else 'English',
        mention=i in mentions,assert_yellow=i in asserted,ambiguous_yellow_head=i==98,
        note={56:'明确浅黄色',86:'对象短语，未断言颜色',89:'黄色修饰棕色',98:'棕黄的复合色，保守不作唯一黄色',100:'黄色修饰棕色'}.get(i)))
write_lines(OUT/'semantic-codes.jsonl',out)
