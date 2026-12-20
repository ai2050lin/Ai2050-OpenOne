"""Read the finished routes capture; align conditions before reduction, no re-acquisition."""
from p4502_base import *
import p4502_routes as rt
from unittest.mock import patch
ROOT=BASE/'channel';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='e6c02de032e66ea34750c8a3afb8090531dfe22562ef6428e6b62a02678479d8'
def prior():
    from p4494_verify import bad
    rt.prior();bad(rt,PAR,'index 2 is out of bounds for axis 1')
    ix=read(rt.D/'runtime.json')
    need(ix['receipt']==file_sha(rt.PF) and ix['plan']==file_sha(rt.ROOT/'plan.json') and
         'done 41/41' in (rt.D/'output.log').read_text(encoding='utf8'),'capture completed')
def design():
    return plan02(__file__,'channel','复用 routes 完整采集，按名称形式分开处理八种条件',
      '沿用 routes 假设与判据。只更正双差中名称形式和交换条件的维序。',
      '原始分数和原生单元均已保存，重核预期锚点与互换对称。原程序在双差把两种名称形式当作八种干预，显式移动倒数第二轴。',
      'CPU 900s 72MiB. No recollection. Original contrasts and gates unchanged. '+str(rt.design()[0]['criteria']),
      dict(parent=PAR),['p4502_network.py','p4502_warning.py','p4502_routes.py'])
def run(q,s):save99(D,q,PAR)
def score(q,s,first):
    def byarm(x,j,tag):return np.moveaxis(segment(x,j,tag),-2,1)
    with patch.multiple(rt,segment=byarm,cpu_log=lambda d:cpu_log(D)):
        return rt.score(q,s,first)
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
