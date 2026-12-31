"""Reuse verified batches. Replace legacy data constructor that requires lock before discovery ends."""
from p4775_panel import *
import p4775_main as x
from p4775_main import s,t,ar,gpu
class Data:
    def __init__(self,d,start,n):
        self.n=n;self.q=ar(n)
        self.x,self.p=x.lib.runner.inputs(d['seq'][start:start+n])
        self.reg=gpu([v+[0]*(s.W-len(v))for v in d['reg'][start:start+n]])
        self.proj=t.cat([s.load('model.layers.31.mlp.'+k+'_proj.weight',t.tensor(anchor))for k in ['gate','up']])*s.load('model.layers.31.post_attention_layernorm.weight')
    def get(self):return self.x[self.q,self.p]
x.lib.Data=Data
x.M=R/'run2'
def main(d):
    prev=x.work
    def replay(doc,start,n,F):
        if start==0:
            path=R/'main/part0.npz';assert sha(path)==read(R/'run2_seal.json')[str(path.relative_to(ROOT))]
            with np.load(path)as p:
                v={k:p[k] for k in p.files}
            np.savez(x.M/path.name,**v)
            s.log('0+384 reuse',7);return v
        return prev(doc,start,n,F)
    x.work=replay
    x.main(d)
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not (R/'run2_seal.json').exists()
        write(R/'run2_seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [src/'p4775_resume.py',R/'seal.json',*list((R/'main').glob('*'))]})
    else:x.runtime.run(main,'run2')
