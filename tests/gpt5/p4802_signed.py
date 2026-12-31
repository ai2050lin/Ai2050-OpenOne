"""Post hoc. Same signed increment per unit across contexts, independent P4801 scale."""
import p4802_retry as engine
from p4802_retry import *
def fixed(b,j,sl,A,z,raw,tr):
    pick=A['pick'];x=z[:,0]
    pre,u=raw[:,0].chunk(2,-1);g=t.nn.functional.silu(pre[:,pick]);u=u[:,pick]
    a=x[:,pick];e=float(abs(a-g*u).max());assert e<.01;tr['gateErr']=max(tr['gateErr'],e)
    y=a.clone()
    for h,unit in enumerate([9562,12412,1409]):
        y[:,h]+=scale[h]*(flag(A,sl,'plus'+str(unit))[:,0].float()-flag(A,sl,'minus'+str(unit))[:,0].float())
    x[:,pick]=y
    A['extra']=t.zeros_like(x[:,:4096])
    tr['increment'].append(cpu(y[:,:11]-a[:,:11]))
    tr['unit'].append(cpu(t.stack([pre[:,pick],g,u,a,y],1)))
if __name__=='__main__':
    verify(R/'retry.json')
    if 'seal'in sys.argv:
        assert not (R/'signed.json').exists()
        with np.load(prev81/'base/native.npz')as f:sc=np.median(abs(f['z'][:149,[9562,12412,1409]]),axis=0)
        write(R/'scale.json',sc.tolist())
        write(R/'signed.json',links([src/'p4802_signed.py',R/'scale.json',R/'signed.md',R/'retry.json',R/'trial/done.json']))
        print(sc)
    else:
        verify(R/'signed.json')
        scale=read(R/'scale.json')
        engine.ARMS=['natural']+[s0+str(i)for s0 in ['plus','minus']for i in [9562,12412,1409]]
        engine.intervene=fixed;engine.stage='signed';engine.go('glm')
