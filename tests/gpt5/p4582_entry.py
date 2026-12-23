"""Capture only blind inputs. The downstream targets are unavailable in this phase."""
from p4582_panel import *
ENTRY=R82/'input3/local'
def base82(tag):
    p=initial82(tag)
    for n in ['quick','panel','freeze','fit','entry']:
        k='p4582_'+n+'.py';p['code'][k]=sha(Path(__file__).with_name(k))
    p['design']=dict(material=sha(PANEL),protocol=sha(R82/'protocol.md'),panel=jsonread(PANEL),scope='No center, local CUDA one stage <1h, P4582 input only B0:7, clean hs8, B0 embedding. No outcome or response selection.')
    return p
def inputs(p,d):
    t,old,log=b.entry(d)
    rows=p['design']['panel']['rows']
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        batches,m,rot=b.packed(t,net,old,rows)
        net.net.model.embed_tokens.to_empty(device='meta')
        start=rows[0]['pos'][4]
        def dump(k):
            x=t.cat([pad(t,w[0])[:,start:start+11]for w in batches])
            np.save(d/f'h{k}.npy',bits82(t,x)[valid(rows)])
        dump(0)
        for l in range(8):
            with net.block(l)as L:
                for z in batches:z[0]=core(t,net,L,z[0],rot,m)[0]
            t.cuda.empty_cache();log(f'blind B{l}',l+1,8)
        dump(8)
if __name__=='__main__':
    p=base82(sys.argv[-1]);b.gpu.__globals__['D']=R82;b.gpu(p,inputs)
