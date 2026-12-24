"""Separate individual and shared components in added states; no endpoint refit."""
from p4599_score import *
def state(tag,final=False):
    dr=valid99(tag) if final else D/tag/'local'
    rr=material();m=345
    g=Family(np.array([v['family']for v in rr[:2*m:2]]))
    lens=np.array([r['end']-5 for r in rr])
    off=np.r_[0,lens.cumsum()]
    j,h=[np.concatenate([np.arange(off[i],off[i+1])for i in range(k,2*m,2)])for k in range(2)]
    starts=np.r_[0,lens[:2*m:2].cumsum()]
    def reduce(x):
        return np.add.reduceat(np.mean(x,1,dtype=float),starts[:-1])/np.diff(starts)
    U=np.load(D97/'grad1/local/basis.npz')['active'][:,:64]
    Y=np.load(dr/'n14.npy')-np.load(dr/'n8.npy')
    out={};pack={}
    for k in ['local','fixed','dynamic','shuffled']:
        P0=np.load(D/(k+'.npy'))
        out[k]={}
        for sig,mode in [(1,'S'),(-1,'D')]:
            x=(P0[j]+sig*P0[h])*.5;y=(Y[j]+sig*Y[h])*.5
            for lab,px,ty in [('full',x,y),('basis',x@U,y@U)]:
                base=reduce(ty*ty);err=reduce((ty-px)**2)
                A,B,C=[g.avg(reduce(z))for z in (ty*ty,px*px,ty*px)]
                shift=mode+lab
                out[k][shift]=dict(gain=reg(g,err,base),norm=float(np.sqrt(B/A)),cos=float(C/np.sqrt(B*A)),base=A)
                pack[k+shift]=err;pack['base'+shift]=base
        print(k,[(z,np.round(u['gain'],4).tolist())for z,u in out[k].items()])
    rec=np.load(dr/'trace.npy').astype(float)[:,:,:2*m:2]
    need(rec.shape==(6,19,m,3,2),'trace')
    report={}
    for j,s in enumerate(['name','question']):
        curves=[]
        for ell,E in enumerate(rec[:,:,:,:,j],8):
            den=E[15,:,2]
            val={k:reg(g,E[i,:,1],den)for i,k in enumerate(arms[:19])}
            phi=phi99({k:E[i,:,1]for i,k in enumerate(arms[:16])})
            curves.append(dict(block=ell,loss=g.avg(den),sharedError=g.avg(E[0,:,0]),gain=val,phi={k:ratio(g,u,den)for k,u in phi.items()}))
        report[s]=curves
        print(s,'state phi',[(k,round(u[0],4))for k,u in curves[-1]['phi'].items()])
    if final:
        save(D/'state.json',dict(predict=out,trace=report))
        np.savez(D/'deltaLoss.npz',**pack)
if __name__=='__main__':state(sys.argv[1],sys.argv[-1]=='final')
