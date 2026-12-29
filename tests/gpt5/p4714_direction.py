"""Supplementary sign diagnostic. Positive means following the new literal match."""
from p4714_score import *
def direction(tag,folder=R):
    base=folder/tag[0]
    y=dict(np.load(base/'test.npz'))
    c=dict(np.load(base/'control.npz'))
    single=c['single'].reshape(NT,2,2,11).argmax(-1)
    ok=(single[:,:,0]==single[:,:,1]).all(1)&(single[:,0,0]!=single[:,1,0])
    out={}
    raw=centered(y['000'])
    trgt=np.array([1,0,0,1])
    def calc(tag1,v):
        x,u=np.split(v.reshape(NT,8,11),2,1)
        overlap=agg(((x*u).sum(-1)/np.maximum(1.e-12,np.linalg.norm(x,axis=-1)*np.linalg.norm(u,axis=-1))))
        def energy(z):return boot(NT)@groupnorm(z)
        avg=energy(x+u);opp=energy(x-u)
        val={'antiShare':ci(opp/(avg+opp)),'cosine':overlap}
        for k,a in [('same',x),('other',u)]:
            b=single[np.arange(NT)[:,None],trgt,0]
            p=single[np.arange(NT)[:,None],1-trgt,0]
            margin=np.take_along_axis(a,b[...,None],2)-np.take_along_axis(a,p[...,None],2)
            val[k]=agg(margin[ok])
        out[tag1]=val
    calc('natural',raw[np.arange(len(raw))^1]-raw)
    for k in ('100','010','001','110','101','011','111','bothFree','prior','early'):
        calc(k,centered(y[k])-raw)
    for k in ('onTop','SPQ','feedback'):calc(k,effects(y)[k])
    write(folder/(tag+'_direction.json'),out)
    print(tag,'direction',[(k,round(out[k]['antiShare'][0],3)) for k in ['natural','100','010','001','111','bothFree','prior','early']])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:] or MODELS:direction(tag)
