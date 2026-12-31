"""Supplemental Qwen cohort, distinct seals, denominators and reports."""
import p4764_score as m
import p4764_audit as au
import p4764_extra as ext
class ExtRun(m.Run):
    def panels(self):return self.idx
def make(panel=ext):
    old=m.R,au.R,m.N,au.N,au.match,au.Run
    try:
        m.R=au.R=panel.R
        m.N=au.N=len(m.read(panel.R/'rows.json'))
        au.match=panel.match;au.Run=ExtRun
        t=ExtRun('qwen')
        return t
    finally:m.R,au.R,m.N,au.N,au.match,au.Run=old
if __name__=='__main__':
    panel=ext
    if 'qualified'in m.sys.argv:import p4764_qualified as panel
    m.R=au.R=panel.R
    m.N=au.N=len(m.read(panel.R/'rows.json'))
    au.match=panel.match;au.Run=ExtRun
    t=ExtRun('qwen');rep=t.report()
    m.write(panel.R/'conclusion.json',{'qwen':rep})
    with (panel.R/'case_results.jsonl').open('w',encoding='utf8')as o:t.cases(o)
    with (panel.R/'case_results.jsonl').open(encoding='utf8')as o:
        audit=au.check('qwen',o);assert not o.read()
    m.write(panel.R/'audit.json',audit)
    print(audit)
