"""Directional atlas and exploratory estimation of common and differential components."""
from p4726_score import *
def atlas(tag):
    d=R/tag;st=np.load(d/'stages.npy').astype(float)
    vec=np.stack([response(a)for a in st[:,0]]) # stage, E/F, pair, form, side, frame, attr, candidate
    dot=lambda v,w:(v*w).sum(-1)
    norms=dot(vec,vec)
    g=(norms[:,1]-norms[:,0])/(norms[:,1]+norms[:,0])
    ef=dot(vec[:,0],vec[:,1])/np.sqrt(norms[:,0]*norms[:,1])
    with (d/'atlas.csv').open('w',encoding='utf-8',newline='')as f:
        wr=csv.writer(f);wr.writerow(['stage','pair','name','side','frame','query','E2','F2','g','cosEF'])
        for idx,value in np.ndenumerate(g):
            wr.writerow([*idx,norms[(idx[0],0,*idx[1:])],norms[(idx[0],1,*idx[1:])],value,ef[idx]])
    out={}
    for group,ids in groups.items():
        x=vec[:,:,ids] # stage, E/F, n, name, side, frame, query, 15
        a,b=x[:,:,:,0],x[:,:,:,1]
        def similarity(u,v):
            # total normalized signed alignment by stage, direction, query
            total=lambda z:z.sum((2,3,4,6))
            return total(u*v)/np.sqrt(total(u*u)*total(v*v))
        avg=lambda z:z.mean(3,keepdims=True)
        half=lambda z:(z[:,:,:,0:1]-z[:,:,:,1:2])*.5
        r=dict(whole=similarity(a,b),common=similarity(avg(a),avg(b)),individual=similarity(half(a),half(b)),wrong=similarity(half(a),np.roll(half(b),1,axis=2)))
        # compare same and reversed alias-side association with shared direction
        aa,bb=half(a)[-1],half(b)[-1]
        v=(aa*bb).sum((0,2,3,4,5));norms2=np.sqrt((aa**2).sum()*(bb**2).sum())
        test=np.random.default_rng(4726).choice([-1,1],(20000,len(ids)))@v
        r['signed']=v.sum()/norms2;r['signP']=(1+(test>=v.sum()).sum())/20001
        out[group]=r
    write(d/'components.json',serialize(out))
    print(tag,[(k,round(v['signed'],4),round(v['signP'],5))for k,v in out.items()])
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:atlas(t)
