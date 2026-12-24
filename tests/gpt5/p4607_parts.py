from p4607_base import *
def audit_parts(tag):
    d=ok7(tag);r=np.load(d/'scores.npz')
    sel,pairs,z,ix,_,_=ids5();ref=np.load(G/'base.npy')[ix].reshape(32,16,11).argmax(-1)
    extra=jsonread(V7/'additional_audit.json');output={}
    for g,(a,b0)in enumerate([('XY','YX'),('UV','VU')]):
        names=[str(g)+'_'+k for k in [a,b0,'only','budget']]
        first=[np.stack([r[k+str(j)].argmax(-1).reshape(32,16)for j in (0,1)])for k in names]
        shared=np.stack([(first[0][j,:,6*j]==z)&(first[1][j,:,6*j]==z)for j in (0,1)])
        for label,y in zip(names,first):
            d0=y!=ref[None]
            leaf=d0[:,:,[2,5,8,11]]
            plant=np.stack([d0[j][:,[6*(1-j)+x for x in (0,1,3,4)]+[14-2*j,15-2*j]]for j in (0,1)])
            assert int(leaf.sum()+plant.sum())==extra[tag+'_'+label]['damage']
            output[label]=dict(n=int(shared.sum()),leaf=int(leaf.sum()),neighbor=int(plant.sum()),
              commonLeaf=int(leaf[shared].sum()),commonNeighbor=int(plant[shared].sum()),
              bySide=np.stack([leaf.sum((1,2)),plant.sum((1,2)),(leaf*shared[:,:,None]).sum((1,2)),(plant*shared[:,:,None]).sum((1,2))]).T.tolist())
    save(V7/'parts.json',output);print(output)
if __name__=='__main__':audit_parts('joint1')
