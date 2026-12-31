from p4776_main import Data,lib,s,t,score,fwd,runtime
from p4777_panel import *
C=R/'pilot';runtime.R=C;lib.G8=anchor
def work(doc):
    for a in [0,384]:
        d=Data(doc,a,384);d.units=anchor
        for l in range(32):
            with s.layers(l)as(b,):fwd(b,l,d)
            if l%8==7:s.log(f'{a} B{l}',(a//384*32+l)*100//64)
        w=s.load('lm_head.weight');np.savez(s.out/f'{a}.npz',**score(d.get(),w));del w,d
def choose():
    rows=read(C/'rows.json');doc=read(C/'llama.json')
    ids=np.concatenate([np.load(C/f'main/{a}.npz')['ids'][:,0]for a in [0,384]])
    ok=ids==np.array([doc['cols'][words.index(r['answer'])][0]for r in rows])
    both=ok.reshape(4,8,3,2,2,2).all(-1).sum((1,3))
    print('both per 16',both)
    style=max(range(4),key=lambda h:(both[h,:2].min(),both[h,:2].sum(),both[h,2].sum(),-h))
    assert not (R/'choice.json').exists()
    write(R/'choice.json',dict(style=style,both=both.tolist(),criteria='max minimum double across mappings x cues, then code sum, direct sum and smallest index'))
    print('style',style)
if __name__=='__main__':
    if 'read' not in sys.argv:runtime.run(work,'main')
    choose()
