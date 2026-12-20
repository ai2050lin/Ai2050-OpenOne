"""Preserve previously computed rows, using both prespecified decision column names."""
from p4505_base import *
import p4505_joint as jo
from p4494_verify import bad
ROOT=BASE/'report';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='2a938fafb490db01f5455e05b4913c18cf4bc724e1fd09acd74c7708d4b2d075'
def prior():
    jo.prior();bad(jo,PAR,'fields not in fieldnames')
def design():
    rule=jo.design()[0]['criteria']
    return plan05(__file__,'report','用完整列名回读原始题实测与加法诊断',
       '原始题与加法诊断是否改变结论按原冻结判据裁决。',
       '只重建 CPU 表格。原始题 strong 和加法 close 各有独立字段，空白为不适用。强制逐项比对已保存逐题与汇总。',
       'No new analyses or choices. Repeat joint criteria exactly. Require comparison to both saved '
       'JSON products with no difference and both column names. CPU900s 72MiB.',dict(parent=PAR,originalRule=rule),
       ['p4505_'+k+'.py' for k in ['bank','routing','repair','compare','windows','natural','plain','joint']])
def run(q,s):save99(D,q,PAR)
def score(q,s,first):
    obj,tab,out=jo.score(q,s,False)
    need(obj==read(jo.D/'conclusion.json') and tab==lines(jo.D),'exact')
    pairs=[dict(target=v['target'],arm=v['arm'],R=v['R'],gain=v['gain'],strong=v.get('strong'),close=v.get('close')) for v in out]
    if first:cpu_log(D)('done',1,1)
    return obj,tab,pairs
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
