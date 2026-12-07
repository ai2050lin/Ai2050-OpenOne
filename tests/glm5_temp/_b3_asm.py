"""Assemble the B3 confirm script: head (main file, cut before swap_test) + tail_a + tail_b."""
import ast, sys
from pathlib import Path
R = Path(r'D:\AI2050\Ai2050-OpenOne')
main = R / 'tests/gpt5/unaided_colour_coefficient_confirm.py'
ta = (R / 'tests/glm5_temp/_b3_tail_a.py').read_text(encoding='utf-8')
tb = (R / 'tests/glm5_temp/_b3_tail_b.py').read_text(encoding='utf-8')
src = main.read_text(encoding='utf-8')
NL = chr(10)
cut = src.index(NL + 'def swap_test')
head = src[:cut].rstrip(NL) + NL


def rep(s, old, new, n=1):
    assert s.count(old) == n, (old, s.count(old))
    return s.replace(old, new)


# make_ctx: filter to new-noun rows for the newobj stratum
head = rep(head, 'def make_ctx(s,spec,mt,qs,nom,names,counts,rng,win,rival,third,TC,CW,CC,DM,KL):',
           'def make_ctx(s,spec,mt,qs,nom,names,counts,rng,win,rival,third,TC,CW,CC,DM,KL,only_new=True):')
head = rep(head, "    rows=np.flatnonzero(mt['stratum']==SIDX[s]);m=len(rows);oldh=mt['old'][rows]",
           "    rows=np.flatnonzero(mt['stratum']==SIDX[s])" + NL +
           "    if s=='newobj' and only_new:rows=rows[np.array([bool(qs[i]['noun_new']) for i in rows])]" + NL +
           "    m=len(rows);oldh=mt['old'][rows]")
# tail_b is appended whole; it must begin with a top-level def
out = head + ta.rstrip(NL) + NL + tb.lstrip(NL)
assert tb.lstrip(NL).startswith('def '), tb[:80]
ast.parse(out)
for bad in ('placeholder', 'if False else', 'False pc_e=False', 'PROB=raw[\'top\']...'):
    assert bad not in out, bad
main.write_text(out, encoding='utf-8', newline='')
(R / 'tests/glm5_temp/_b3_asm.txt').write_text('ok lines=%d head=%d ta=%d tb=%d' % (out.count(NL), head.count(NL), ta.count(NL), tb.count(NL)), encoding='utf-8')
