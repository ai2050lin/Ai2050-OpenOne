"""Additional retrieval checks outside the behaviour-selected pool."""
from p4653_geometry import *
def compute(tag):
    check_write(B,32<<20)
    items=read(B/'qualification.json')['items']
    ix=np.array([o['index']for o in items if o['clean']])
    full=np.array([items[i]['full']for i in ix])
    clean=np.where(full)[0]
    color=np.array([items[i]['gold']for i in ix])
    r=read(B/(tag+'.json'))
    xnames=[items[i]['names']for i in ix]
    def load(h):
        return np.load(root(tag)/('h%d.npy'%h))[:-2].reshape(len(items),3,2,2,-1)[ix,:,:,0].astype(float)
    h0=load(0)
    # Use a centre excluding all reserved intervention blocks.
    train=np.array([not items[i]['heldout'] for i in ix])
    def normed(v):return normalized(v-v[train].mean(0,keepdims=True))
    def compare(v,w):return v[:,1:]@w[:,0].T
    same=color[:,None]==color
    pool=np.ones_like(same)
    def rate(sim,sel,allowed):
        winner=np.where(allowed[:,None],sim,-np.inf)
        win=winner==winner.max(2,keepdims=True)
        hit=(win/win.sum(2,keepdims=True))[np.arange(len(ix)),:,np.arange(len(ix))]
        return [float(hit[sel].mean()),*hit[sel].mean(0).tolist()]
    def summary(x):
        return dict(all=rate(x,np.ones(len(ix),bool),pool),eligible=rate(x,full,pool),outside=rate(x,~full,pool),
            heldout=rate(x,~train,pool),same=rate(x,same.sum(1)>1,same),sameEligible=rate(x,full&(same.sum(1)>1),same))
    out={'n':len(ix),'eligible':len(clean),'heldout':int(sum(~train))}
    E=normed(h0[:,:,0])
    for h in [0,1,4,8,14,20]:
        v=load(h);z=normed(v[:,:,0])
        y=normed(v[:,:,1])
        out[str(h)]=summary(compare(z,z))
        out[str(h)+'raw']=summary(compare(normalized(v[:,:,0]),normalized(v[:,:,0])))
        out[str(h)+'cross']=summary(compare(z,y))
        if h==8:
            delta=v[:,:,0]-h0[:,:,0]
            out['onlyNew']=summary(compare(normed(delta),normed(delta)))
            out['newReader']=summary(compare(normed(delta),E))
            # Distribution of per-coordinate contributions to squared distance, no learned rotation.
            d=(z[:,1]-z[:,0])**2;d=d/d.sum(-1,keepdims=True)
            out['n90']=float(np.mean(1+(np.cumsum(np.sort(d,axis=1)[:,::-1],axis=1)<.9).sum(1)))
            out['top1']=float(d.max(1).mean())
    write(B/(tag+'_identity.json'),out)
    print(tag,len(ix),len(clean),out['n90'])
    for key in ['0','8','8raw','8cross','onlyNew','newReader']:print(key,*[round(out[key][k][0],3)for k in ['all','outside','heldout','same']])
if __name__=='__main__':
    for tag in tags:compute(tag)
