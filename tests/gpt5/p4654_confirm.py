from p4654_audit import *
def run(tag):
    q,idx,y,z,st,blocks=load(tag)
    pred=np.load(B/(tag+'_forecast.npz'))
    t=idx[:,0]
    actual=gap(y[t][:,:,[1,2]]).max(-1)
    def ci(v):return bootstrap(v,blocks)
    def score(k):return abs(actual-pred[k][t,...,-1]).mean((1,2))
    out={'gain':{k:ci(score(k)-score('h8'))for k in ['mean','form','h0','prefix','tail','mix']}}
    names=np.array([v['gold']for v in q['items']])
    ix=read(O53/(tag+'_geometry.json'))['index']
    mask=names[ix,None]==names[None,ix]
    def hit(a,b):
        x=np.where(mask[:,None],a[ix,1:]@b[ix,0].T,-np.inf)
        return int((x.argmax(-1)==np.arange(len(ix))[:,None]).sum())
    for k in [8,14,20]:
        a=np.load(O53/(tag[0]+'1')/('h%d.npy'%k))[:-2].reshape(139,3,2,2,-1)
        b=np.load(B/read(B/'inputs.json')[tag]/('h%d.npy'%k))[:139*6].reshape(a.shape)
        v=np.stack([a[:,:,0],b[:,:,0],b[:,:,1],a[:,:,1]],2).astype(float)
        assert np.max(abs(a[:,:,:,0]-b[:,:,:,0]))<.002
        z0=normalized(v-v.mean(0))
        for l,r in enumerate(['name','end']):
            out[str(k)+r]=[[hit(z0[:,:,i,l],z0[:,:,j,l])for j in range(4)]for i in range(4)]
    out['strictBlocks']=int(len(set(blocks[st])))
    out['all12Both']=int(((y.argmax(-1)==names[:,None,None]).all((1,2))).sum())
    write(B/(tag+'_confirm.json'),out)
    print(tag,out['gain'],out['8name'],out['8end'],out['all12Both'])
if __name__=='__main__':
    for t in tags:run(t)
