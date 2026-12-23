"""P4585. Reuse the exposed, verified P4583 panels, native Qwen snapshot and readout."""
from p4583_eval import *
R85=P/'p4585'
PRE83='8717b218b008e1863df2cbf386d7fa1f49dd4a840e1cef0e1c839d106d3a16b6'
def go(tag,fn,**kw):
    check_write(P,12*2**30)
    check(R83/'final.json',PRE83)
    for f,h in jsonread(R83/'final.json')['files'].items():check(ROOT/f,h)
    p=initial82(tag);p.update(phase=4585,parent=PRE83)
    p['design']=dict(protocol=sha(R85/'protocol.md'),scope='offline CUDA one model one stage <1h. Base files immutable. Temporary parameter and adapter deltas only.',**kw)
    for x in Path(__file__).parent.glob('p4585_*.py'):p['code'][x.name]=sha(x)
    p['environment'].update(weight_change='ephemeral, no base file updates')
    b.gpu.__globals__['D']=R85;b.gpu(p,fn)
def verify85(tag):
    root=R85/tag;d=root/'local';ix=jsonread(d/'index.json')
    check(root/'offline_plan.json',ix['plan']);need(ix['state']=='completed',tag)
    for f,h in ix['files'].items():check(d/f,h)
    return d
