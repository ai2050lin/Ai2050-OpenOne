"""Post hoc paired comparison of path order before and after norm balancing."""
from p4718_score import *
def contrast(tag):
    path=verify(tag);a=dict(np.load(path/'test.npz'))
    ops={k:response(a[k])-response(a['common'])[:,:,:,None] for k in ['nativeV','nativeQK','nativeFull','V','QK','QKV','Q','K']}
    raw=a['offsets'].astype(float)
    w=read(R/f'{tag}.json')['model'];kv=w['width']//w['heads']*w['kv_heads']
    x=raw-raw.mean(1,keepdims=True)
    lengths=[float(np.linalg.norm(h)/2)for h in np.split(x,[kv,2*kv],axis=-1)]
    result=dict(KVQ=lengths,equal=float(np.linalg.norm(a['units'])),cells=[])
    for j in range(3):
        g={k:v[j]for k,v in ops.items()}
        def adv(k,b,y):return (sq(g[y]-g[b])-sq(g[y]-g[k]))/sq(g[y])
        old=adv('nativeV','nativeQK','nativeFull');new=adv('V','QK','QKV')
        out=dict(original=ci(old),balanced=ci(new),shift=ci(new-old))
        for k in ['Q','K','QK']:
            out['Vover'+k]=ci(np.sqrt(sq(g['V'])/sq(g[k])))
        for k in ['QK','V']:
            out['align'+k]=ci(avg(cos(g[k],g['native'+k])))
        result['cells'].append(out)
    print(tag,lengths,result['equal'],result['cells'][0])
    write(R/f'{tag}_balance.json',result)
if __name__=='__main__':
    check_write(R,1<<23)
    for tag in sys.argv[1:] or MODELS:contrast(tag)
