from p4778_panel import *
from p4776_main import Data,lib,s,t,score,fwd,runtime
runtime.R=C;lib.G8=anchor
def work(doc):
    d=Data(doc,0,len(doc['seq']));d.units=anchor
    for l in range(32):
        with s.layers(l)as(b,):fwd(b,l,d)
        if l%4==3:s.log(f'pilot B{l}',l*100//32)
    t.cuda.empty_cache();w=s.load('lm_head.weight')
    np.savez(s.out/'scores.npz',**score(d.get(),w))
def choose():
    rows=read(C/'rows.json');doc=read(C/'llama.json')
    ok=np.load(C/'main/scores.npz')['ids'][:,0]==[doc['cols'][words.index(r['answer'])][0]for r in rows]
    v=ok.reshape(3,8,2,2,2,2).all(-1).sum((1,3))
    j=max(range(3),key=lambda h:(v[h].min(),v[h].sum(),-h))
    write(R/'choice.json',dict(key=codes[j],both=v.tolist()));print(v,codes[j])
if __name__=='__main__':runtime.run(work,'main');choose()
