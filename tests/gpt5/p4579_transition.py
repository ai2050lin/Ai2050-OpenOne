"""Does causal linear mixing of previous question positions explain the A response?
The input requires paired F/E, never a target position in the future.
"""
from p4579_base import *
TAGS=['total','new','readE','readF','carryF','carryE','interaction']
METHOD=['copy','mean','diagonal','triangular','affine','ownBias']
S=568
def data(f,i,j):
    def load(d,tag):
        v=np.load(d/f'hs{tag}_{f}.npy',mmap_mode='r')
        return (v[i:j].astype('u4')<<16).view('f4').astype('f8')
    h=load(D,20);x=h[:,0]-h[:,1]
    e,a,b,u=load(Z,26).transpose(1,0,2,3)
    read=a-e;read2=b-u
    return x,np.stack([b-e,b-e-x,read,read2,b-a,u-e,read2-read],1)
def sums(f):
    for i in range(0,S,32):
        x,y=data(f,i,min(i+32,S))
        if i==0:
            XX=np.zeros((7,7));YX=np.zeros((len(TAGS),7,7))
            X=np.zeros_like(x[0]);Y=np.zeros_like(y[0])
        X+=x.sum(0);Y+=y.sum(0)
        XX+=(x@x.transpose(0,2,1)).sum(0);YX+=(y@x[:,None].transpose(0,1,3,2)).sum(0)
    return XX/S,YX/S,X/S,Y/S
def solve(f):
    u,v,x,y=sums(f)
    def triangles(a,b):
        B=np.zeros_like(b)
        for j in range(1,8):
            B[:,j-1,:j]=b[:,j-1,:j]@np.linalg.inv(a[:j,:j])
        return B
    diagonal=np.eye(7)*v/np.diag(u)
    tri=triangles(u,v)
    affine=triangles(u-x@x.T,v-y@x.T)
    W=np.stack([np.broadcast_to(np.eye(7),v.shape),np.zeros_like(v),diagonal,tri,affine,np.eye(7)*(v-y@x.T)/np.diag(u-x@x.T)])
    bias=np.zeros((len(METHOD),*y.shape))
    bias[1]=y;bias[4:]=y-W[4:]@x
    need(not np.triu(W,1).any(),'causal')
    return W,bias
def stats(src,dst,W,bias):
    # Contract along coordinates once. Mean bias is nonzero for three models.
    result=[]
    for i in range(S,N*4,40):
        x,y=data(dst,i,min(i+40,N*4))
        xx=x@x.transpose(0,2,1)
        xy=y@x[:,None].transpose(0,1,3,2)
        yy=(y*y).sum(-1)
        sse=(yy[:,None]+np.einsum('mtij,njk,mtik->nmti',W,xx,W,optimize=True)
             -2*np.einsum('mtij,ntij->nmti',W,xy))
        for j in [1,4,5]:
            sse[:,j]+=((bias[j]**2).sum(-1)-2*np.einsum('tid,ntid->nti',bias[j],y))
            if j>=4:sse[:,j]+=2*np.einsum('tij,tid,njd->nti',W[j],bias[j],x,optimize=True)
        if i==S:
            actual=W@x[:1,None,None]+bias-y[:1,None]
            need(np.allclose(sse[0],(actual**2).sum(-1)[0],rtol=1.e-7,atol=1.e-10),'quadratic identity')
        result.append(np.concatenate([sse,yy[:,None]],1))
    err=np.concatenate(result).reshape(-1,4,len(METHOD)+1,len(TAGS),7).sum(1)
    np.save(O/f'transition{src}{dst}.npy',err)
    total=err.sum(-1)
    draws=boot(np.pad(total,[(142,0),(0,0),(0,0)]),splits['new']).reshape(4001,len(METHOD)+1,len(TAGS))
    r=1-draws[:,:-1]/draws[:,[-1]]
    pos=1-err.sum(0)[:-1]/err.sum(0)[[-1]]
    print(clock(),src,dst,'G',np.round(r[0,4],3),flush=True)
    return dict(g=ci(r),position=pos.tolist(),triMinusDiag=ci(r[:,3]-r[:,2]),affineMinusMean=ci(r[:,4]-r[:,1]),affineMinusOwn=ci(r[:,4]-r[:,5]),
       energyRelativeToTotal=(draws[0,-1]/draws[0,-1,0]).tolist())
def run(src):
    W,bias=solve(src)
    result={}
    for dst in range(2):result[str(dst)]=stats(src,dst,W,bias)
    save(O/f'transition{src}.json',dict(code=sha(Path(__file__)),labels=TAGS,methods=METHOD,coeff=W.tolist(),results=result))
if __name__=='__main__':
    with threadpool_limits(limits=4):run(int(sys.argv[-1]))
