"""Rerun the entry protocol with a lossless BF16 to FP32 conversion for pin indexing.
Private module instances preserve the original failed entry and its exact frozen design.
"""
import importlib.util
from p4506_base import *
import p4506_entry as failed,p4506_terminal as original
ROOT=BASE/'replay';D=ROOT/'local'
FAILED='7c08f5caefd03b41ec0d2558d3c08916e8f5b0f13a713c785e8d4976193aa333'
def private(name):
    spec=importlib.util.spec_from_file_location(name+'_offline',HERE/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
def intervene(t,heads,natural,W,l,measure):
    return original.intervene(t,heads,natural.to(heads.dtype),W,l,measure)
tr=private('p4506_terminal')
tr.intervene=intervene
analysis=private('p4506_entry')
analysis.D=D
score=analysis.score
def prior():
    prior06()
    d=failed.D;z=read(d/'index.json')
    need(file_sha(d/'index.json')==FAILED and z['state']=='failed' and 'Index put requires' in z['error']
        and src.inventory(d)==z['files'] and failed.design()[0]==read(failed.ROOT/'offline_plan.json'),'entry')
def design():
    return plan06(__file__,'replay','末位何时携带物种差异，四个注意力头分别传递多少',
        '若旧 42 题主要依赖末位已有的物种信号，较早切换末位来源应消除这批分歧。若两个原候选头主导读出，单独固定它们应比等投影量的邻头更接近四头联合固定。',
        '按供体索引，全部前文保持天然。指定层起用另一植物天然末位，在本题位置旋转下重算至答案。B23 固定四头全因子，逐头做等 O 范数邻头对照，交换同种异名和同属错配。复用 plain 自然、四头固定、两种跨名称和四头自由五个锚。',
        'Exposed Qwen3 only. Cuts at entries, not an additive partition. Exact control at B0; B23 free and all pin, alias and wrong native first15 and U9998 exact, tail32 <1e-4. '
        'Target residual before B23 = C23-natural. A cut preserves residual if R>.75 lower>.60, sign lower>.5. '
        'Strong single pin: against all minus free R>.5 signed lower>.5, gain >=.1 lower>0 vs O-matched neighbour and vs zero for last marginal. Require matched p99 relative norm error <=.05. '
        'Alias requires nearest of both peers in both directions on flower minus fruit in >=43/85, >=11/21 stable and pooled matched closer than mismatch by >=10% with positive family lower. '
        'Both frames 10/11 native and tail32 single and double. Head interactions descriptive. 4000 family draws seed4475. Lossless zero conflicts. CUDA2700s 72MiB.',
        dict(retryOf=FAILED,fix='promote BF16 head target before FP32 indexed assignment',arms=tr.NAMES,entry=tr.START,source=tr.SOURCE,heads=[list(v) for v in tr.PINS]),['p4506_terminal.py','p4506_entry.py'],True)

def run(q,s):save99(D,q,FAILED);tr.trace(D,q)
if __name__=='__main__':launch06(ROOT,design,run,score,prior,True)
