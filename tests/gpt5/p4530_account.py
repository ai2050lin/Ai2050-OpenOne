"""Accounting for projection changes on measured residual increments, not causal attributions."""
import p4524_base
from p4530_native import *
FIELDS30=['change','write','length','sumProjected','rounding','start','end']
def indices30(M,flip=False):
    a=M['used'];p=np.searchsorted(a,M['p']^int(flip));u=np.searchsorted(a,M['q']^int(flip))
    need(np.array_equal(a[p],M['p']^int(flip))and np.array_equal(a[u],M['q']^int(flip)),'indices')
    return M['selector'],p,u
def ledger30(q,log):
    M=panel28(M30);L=panel28(F30)['y'];rows=readcsv16(M30)
    W=panel28(S29)['answer34_W']
    output=[];cases=[];Z=[];gains=[];errors=[]
    actual=M['used'];n=len(rows);orig=M['origin'][actual];index=indices30(M);both=[indices30(M,x)for x in (0,1)]
    D=np.zeros((2,7,2,n,len(FIELDS30)));gains=np.zeros((7,2,len(actual)))
    x=B17(fetch30(orig,27,3)).astype(float)
    for l in range(27,34):
        z,p=blocks30(l)
        mid=B17(z['mid']).astype(float);end=B17(fetch30(orig,l+1,3)).astype(float)
        for step,(a,b0,k,key)in enumerate([(x,mid,'head','O'),(mid,end,'z','D')]):
            A=W@a.T;B=W@b0.T
            r=1/np.linalg.norm(a,axis=1);s=1/np.linalg.norm(b0,axis=1)
            scale=(r+s)*.5;gains[l-27,step]=scale
            first=A*r;last=B*s
            raw=(B-A)*scale
            length=(A+B)*.5*(s-r)
            contribution=p[key].astype(float)@B17(z[k]).astype(float).T*scale
            drift=raw-contribution
            for h,(which,i,j) in enumerate(both):
                for k,field in enumerate((last-first,raw,length,contribution,drift,first,last)):
                    D[h,l-27,step,:,k]=field[which,i]-field[which,j]
            if not step:errors.append(float(abs(first-L[l-27][:,actual]).max()))
            else:errors.append(float(abs(last-L[l-26][:,actual]).max()))
        x=end;log('B'+str(l),l-26,8)
    start=D[:,0,0,:,5];final=D[:,-1,1,:,6];summed=D.sum((1,2))
    er=max(errors+[float(abs(start+summed[:,:,0]-final).max()),float(abs(D[...,0]-D[...,1]-D[...,2]).max()),
                    float(abs(D[...,0]-D[...,2]-D[...,3]-D[...,4]).max())])
    mae=float(abs(D[...,4]).mean())
    need(er<1e-8,'telescope')
    for flip in (0,1):
        s,i,j=both[flip]
        for pool,mask in masks30(M).items():
            for group,idx in [('dominated',mask&M['dominated']),('other',mask&~M['dominated'])]:
                vec=summed[flip,idx];delta=vec[:,0]
                view=D[flip].reshape(14,n,-1)
                subsets=[('sum',view),('attention',view[::2]),('mlp',view[1::2])]+[
                    ('B'+str(h//2+27)+('_att' if h%2==0 else '_mlp'),view[h:h+1])for h in range(14)]
                for name,k in subsets:
                    part=k[:,idx].sum(0)
                    output.append(dict(pool=pool,group=group,orderFlip=flip,component=name,n=int(idx.sum()),
                         start=float(k[0,idx,5].mean()),end=float(k[-1,idx,6].mean()),
                         change=float(part[:,0].mean()),write=float(part[:,1].mean()),norm=float(part[:,2].mean()),
                         absChange=float(abs(part[:,0]).mean()),negative=int((part[:,0]<0).sum()),
                         projected=float(part[:,3].mean()),error=float(abs(part[:,4]).mean()),
                         share=float(part[:,0]@delta/(delta@delta))))
        for k,row in enumerate(rows):
            a=D[flip,:,:,k];flat=a.reshape(14,-1);first=start[flip,k];last=final[flip,k]
            cases.append(dict(pool=row['pool'],code=row['code'],targetQuery=actual[i[k]],rivalQuery=actual[j[k]],rival=row['rival'],dominated=row['dominated'],
                orderFlip=flip,start=first,final=last,att=a[:,0,0].sum(),mlp=a[:,1,0].sum(),raw=flat[:,1].sum(),length=flat[:,2].sum(),
                projection=flat[:,3].sum(),rounding=flat[:,4].sum(),**{'hs'+str(l+28):a[l,1,6]for l in range(7)}))
    archive20(A30,parts=D,scales=gains);log('close',8,8)
    return dict(shape=list(D.shape),fields=FIELDS30,error=er,projectedRoundingMAE=mae,unitGate=mae<=.01,
       limit='Target minus strongest recorded rival in frozen external answer34 readout. Sign conditioned by selection. Flip reverses both layouts on the very same pair, not a fresh sample. Start and end for attention and MLP subtotals refer to first and last included boundary. Raw projection remainder includes BF16 residual arithmetic and FP32 column projection.'),cases,output
if __name__=='__main__':
    stage30(A30,ledger30,SPEC30['analysis']+' Record actual Y changes, symmetric decomposition per attention and MLP, matched fixed witnesses plus opposite layout and controls. Mean error gate before single component claims.',[M30,C30,F30],['p4530_native.py'])
