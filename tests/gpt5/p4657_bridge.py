from p4657_stats import *
def bridge(tag):
    a=B/(tag[0]+'2');c=B/(tag[0]+'3')
    y=y2(tag);z=cen(np.load(c/'scores.npy').astype(float))
    lookup=read(c/'spec.json')
    raw=np.load(a/'write.npy',mmap_mode='r')[-8*n:].reshape(2,2,n,2,-1)
    d=raw[:,:,:,1].astype(float)-raw[:,:,:,0]
    out={}
    for j in [0,1]:
        f,h=cen(y[:,j,:,1]-y[:,j,:,0])
        v={};v.update({'raw_'+k:val for k,val in pieces(d[0,j],d[1,j]).items()})
        def item(k):return z[lookup.index(k),j]
        for name,x,partial in [('name',h-f,item('nameSwap')-item('native')),
                              ('tail',h[pair]-f,item('tailSwap')-item('native')),
                              ('D',item('native')-item('pairErase'),item('pairAlias')-item('pairErase')),
                              ('rev',item('native')-item('pairErase'),item('pairWrong')-item('pairErase'))]:
            v[name+'_gain']=(sq(x)-sq(x-partial),sq(x))
            v[name+'_norm']=(sq(partial),sq(x))
            v[name+'_proj']=((partial*x).mean(-1),sq(x))
        for panel in ['daily','plant']:
            for part,mask in [('all',pop==panel),('both',(pop==panel)&ok(y2('qwen'))&ok(y2('glm')))]:
                est=estimate(boot(mask),v)
                for k in est:
                    if k.endswith('_norm'):est[k]=np.sqrt(est[k]).tolist()
                out[f'{panel}_{j}_{part}']=est
    write(B/(tag+'_bridge.json'),out)
if __name__=='__main__':
    for tg in sys.argv[1:]or tags:bridge(tg)
