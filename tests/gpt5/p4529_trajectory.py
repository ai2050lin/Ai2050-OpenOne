"""Native coordinates, no readout-trained probe. Same-species state distances and natural pair contrasts."""
import p4524_base
from p4529_base import *
def traj29(q,log):
    r,m=samples29();n=len(r);a=layout16()
    u,ix=np.unique(m['slots'].ravel(),return_inverse=True)
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    seq=[[set(tok.encode(x[k],add_special_tokens=False).ids)for k in ('taxon','historical','common')]for x in r]
    pairs=np.array([(i,j)for i,j in itertools.combinations(range(164),2)
              if (r[i]['family'],r[i]['genus'])==(r[j]['family'],r[j]['genus'])])
    i,j=pairs.T;N=len(i)
    same=m['gold'][i]==m['gold'][j]
    clean=np.array([not bool((seq[k][0]|seq[k][1]|seq[t][0]|seq[t][1])&(seq[k][2]|seq[t][2]))for k,t in pairs])
    need((~same).sum()==123,'genus links')
    fields=dict(full=np.ones(N,bool),same=same,different=~same,clean=clean,sameClean=clean&same)
    Y=panel28(C28)['bases'][0]
    E=panel28(AUX23);sw=E['answer34_W']
    # axis0 raw cosine geometry, axis1 subtract direct palette subspace with lengths unchanged
    dist=np.zeros((41,4,2,n,3));edges=np.zeros((41,4,2,N,2,2))
    key=np.zeros((64,n,3,2));level=np.zeros((35,64,n,3,2))
    rows=[];cases=[];names=['name','flower','boundary','answer'];meta=groups29(m)
    for l in range(41):
        H=slice26(a,u,l);B=H[ix].reshape(n,3,2,4,-1)
        # Part-first prefix contains no object yet. Check equality before using that negative control.
        need(np.array_equal(B[:,:,1,1],np.broadcast_to(B[0,0,1,1],B[:,:,1,1].shape)),'prefix')
        for p in range(4):
            X=unit23(B17(B[:,:,:,p]).astype(float));D=X@Y
            if p==0 and l==12:key[:]=np.einsum('sd,nbod->snbo',E['name12_W'],X,optimize=True)
            if p==3 and l<=34:level[l]=np.einsum('sd,nbod->snbo',sw,X,optimize=True)
            for h,A in enumerate((X,D)):
                name=((A[:,0]-A[:,1])**2).sum(-1).mean(1)
                order=((A[:,:2,0]-A[:,:2,1])**2).sum(-1).mean(1)
                cross=((A[:,:2]-A[:,2,None])**2).sum(-1).mean((1,2))
                dist[l,p,h]=np.stack([name,order,cross],1)
                for b,o in itertools.product(range(2),repeat=2):
                    L=A[i,b,o]-A[j,b,o];R=A[i,2,1-o]-A[j,2,1-o]
                    edges[l,p,h,:,b,o]=(L*R).sum(-1)
            dist[l,p,1]=dist[l,p,0]-dist[l,p,1]
            edges[l,p,1]=edges[l,p,0]-edges[l,p,1]
            if p==1:need(abs(edges[l,1]).max()<1e-12,'invisible PN')
            for h in [0,1]:
                for label,t in fields.items():
                    if not t.any():continue
                    z=edges[l,p,h,t];rate=np.where(z>1.e-7,1.,np.where(z< -1.e-7,0.,.5))
                    cases.append(dict(layer=l,position=names[p],subtract=h,pool=label,pairs=int(t.sum()),
                       genera=len(set(r[k]['genus']for k in i[t])),families=len(set(r[k]['family']for k in i[t])),
                       current=float(rate[:,0].mean()),historical=float(rate[:,1].mean()),
                       both=int((z>1.e-7).all((1,2)).sum()),nowStrict=int((z[:,0]>1.e-7).all(1).sum()),oldStrict=int((z[:,1]>1.e-7).all(1).sum()),
                       nowMean=float(z[:,0].mean()),oldMean=float(z[:,1].mean())))
                for label,t in meta.items():
                    z=dist[l,p,h,t]
                    rows.append(dict(layer=l,position=names[p],subtract=h,scope=label,n=len(z),alias=float(z[:,0].mean()),
                      order=float(z[:,1].mean()),common=float(z[:,2].mean()),aliasLarger=int((z[:,0]>z[:,1]+1.e-12).sum())))
        if not l%3:log('hs'+str(l),l+1,42)
    need(np.min(dist)>-1.e-10 and abs(dist[0,3]).max()<1.e-12 and abs(dist[0,0,0,:,1]).max()<1.e-12,'origin')
    archive20(T29,dist=dist,edges=edges,pairs=pairs,same=same,clean=clean,key=key,level=level)
    log('record',42,42)
    return dict(unique=len(u),sameGenus=N,sameColor=int(same.sum()),different=int((~same).sum()),fullyDisjoint=int(clean.sum()),
      limit='Squared distance of unit states. Only within-genus assignment uses common versus current or historical at opposite layout, ties within 1e-7 half, strict all positive. PN flower is a causal invisibility check. No choice of best layer. Full 164 only for pairs. Direct span subtracted without renormalization.'),cases,rows
if __name__=='__main__':
    stage29(T29,traj29,SPEC29['native']+' Genus assignments at opposite order via dot of scientific pair difference and common pair difference, require both names x both orders signed strictly positive. Control both common names sharing no tokens with either scientific version of either species. Save frozen guard positions for later.',[M29])
