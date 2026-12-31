"""All prompts scored independently before interventions."""
from p4784_panel import *
from p4776_main import lib,s,t,score,runtime,ar
from p4772_main import step,runner
runtime.R=lib.R=R
def run(doc):
    for start in range(0,len(doc['seq']),384):
        check_write(R,2<<30);ids=doc['seq'][start:start+384];x,p=runner.inputs(ids)
        for l in range(32):
            with s.layers(l)as(b,):step(b,x,s.rot)
            if l%8==7:s.log(f'{start}+{len(ids)} B{l}',int(100*(start+len(ids)*(l+1)/33)/len(doc['seq'])))
        last=x[ar(len(ids)),p];del x;t.cuda.empty_cache()
        w=s.load('lm_head.weight');out=score(last,w);del w
        assert all(np.isfinite(v).all()for v in out.values())
        np.savez(M/f'part{start}.npz',**out)
        s.log(f'calibration {start+len(ids)}',int(100*(start+len(ids))/len(doc['seq'])))
if __name__=='__main__':runtime.run(run,'main')
