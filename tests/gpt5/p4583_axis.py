"""Exploratory exact matched alternative output basis. No opened-target reweighting."""
import p4583_eval as ev
import p4583_learn as fit83
from p4583_eval import *
def endpoint_basis():
    change=full(DEV/'s12.npy')-t.from_numpy(un(references('h8'))).cuda()
    change-=change.mean(0)
    _,e=t.linalg.eigh(change.T@change)
    u=t.linalg.qr(e[:,-1024:].flip(1).double(),mode='reduced').Q.float()[:,:256].contiguous()
    need((u.T@u-t.eye(256,device='cuda')).abs().max().item()<1.e-4,'endpoint')
    return u
if __name__=='__main__':
    stage=sys.argv[-1]
    p=initial82(stage);p.update(phase=4583,parent=PRE82)
    p['design']=dict(protocol=sha(R83/'protocol.md'),appendix=sha(R83/'axis.md'),reference=sha(EV/'index.json'),scope='Exploratory basis intervention, all variants and optimizer settings unchanged, CUDA serial <1h.')
    for z in Path(__file__).parent.glob('p458[23]_*.py'):p['code'][z.name]=sha(z)
    b.gpu.__globals__['D']=R83
    if stage=='axis1':
        fit83.basis=endpoint_basis
        b.gpu(p,fit83.fit)
    else:
        ev.TR=R83/'axis1/local'
        need(jsonread(ev.TR/'index.json')['state']=='completed','stage')
        p['design']['train']=sha(ev.TR/'index.json')
        b.gpu(p,ev.evaluate83)
