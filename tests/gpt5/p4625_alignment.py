"""Exploratory comparison of cross-name directional covariance after live interventions."""
from p4625_score import *
def main():
    check_write(Y,1<<23)
    rr=read(Y/'design.json')['test'];n=len(rr)
    obs=np.load(Y/'test1/d.npy',mmap_mode='r')
    f=np.load(Y/'record.npz');ok=f['ok']
    gs=groups(rr,ok)
    out={}
    for reg,sl in [('prefix',slice(9)),('query',slice(9,None)),('logits',None)]:
        u=pair(obs[:,:,:,sl]).reshape(len(arms),n,2,-1)if sl is not None else f['real11']
        # Cross terms retain orientation and include no self-squares.
        def rep(z):return np.repeat(z[:,None],2,1)
        def align(z):return rep(cosine(z[:,0],z[:,1]))
        tag=out[reg]={};ref=align(u[0])
        for name,g in gs.items():
            if not g.n:continue
            r=tag[name]={}
            for i,m in enumerate(arms[:8]):
                a=align(u[i])
                r[m]=dict(cos=g.mean(a),loss=g.mean(ref-a))
                if i:
                    v=u[0]-u[i]
                    r[m]['changeCross']=g.mean(align(v))
                    r[m]['transferProjection']=g.ratio(dot(v,u[0,:,::-1]),sq(u[0]))
            # Paired differences in squared perturbation size relative to original energy
            for label,a,b in [('attnMLP',5,6),('PV',1,2),('GateUp',3,4)]:
                ee=f[reg+'_change']
                r[label]=g.ratio(ee[a]-ee[b],f[reg+'_base'])
        print(reg,[(k,round(r0['cos'][0],3),round(r0['loss'][0],3))for k,r0 in tag['all'].items()if type(r0)==dict])
    write(Y/'alignment.json',out)
if __name__=='__main__':main()
