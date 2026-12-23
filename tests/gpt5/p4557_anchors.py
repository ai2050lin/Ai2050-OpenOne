"""Does alias ranking persist with a means reference that contains no decision candidates?"""
from p4557_base import *
def rounds(size,seed):
    # Common four-item blocks. Every owner appears equally often. Remaining roster only forms the outside mean.
    rng=np.random.default_rng(seed);ids=np.arange(size)
    order=np.array([rng.permutation(size)for _ in range(16)])
    q=np.stack([np.roll(order,k,axis=1)for k in range(size)],1).reshape(-1,size)
    I=np.eye(size)[q[:,:4]]
    return q[:,:4],{'direct':I,'internal':I-I.mean(1,keepdims=True),'external':I-np.eye(size)[q[:,4:]].mean(1,keepdims=True)}
def assignment(G,H):
    def prod(i,j):return (H@G[:,:,i,j])@H.transpose(0,2,1)
    result=[]
    for f in range(2):
        a,b=2*f,3-2*f
        left=np.diagonal(prod(a,a),axis1=1,axis2=2);right=np.diagonal(prod(b,b),axis1=1,axis2=2)
        cos=prod(a,b)/np.sqrt((left[:,:,None]*right[:,None,:]).clip(1.e-18))
        for v in (cos,cos.transpose(0,2,1)):
            delta=v-np.diagonal(v,axis1=1,axis2=2)[:,:,None]
            result.append((delta.max(-1)<1e-7)/(abs(delta)<1e-7).sum(-1))
    return np.stack(result,-1)
def scores(G,coords):
    q,hs=coords;out=[]
    for H in hs.values():
        M=assignment(G,H)
        val=np.stack([M.mean(-1),(M==1).all(-1)],-1)
        out.append(np.array([val[q==j].mean(0) for j in range(len(G))]))
    return np.stack(out,1)
def run(d,store):
    mat=doc();sub=mat['subjects'];names=np.array([x['genus']for x in sub]);n=len(names)
    original=p56.field('internal');ref=p56.field('focus')
    matrix=original['gram16'][:,0].astype(float);inputs=original['gram0'][0,0].astype(float);target=ref['gram16'][0,0].astype(float)
    lookup=np.full((n,n),-1,int);lookup[tuple(original['edges'].T)]=np.arange(len(inputs))
    labs=['emb','native','cut','first8','focus'];data=np.zeros((n,len(labs),3,2));valid=np.zeros(n,bool)
    for k,name in enumerate(sorted(set(names))):
        i=np.flatnonzero(names==name)
        if len(i)<6:continue
        valid[i]=True
        ords=rounds(len(i),455700+k)
        for j,z in enumerate([inputs,matrix[0],matrix[1],matrix[5],target]):
            data[i,j]=scores(z[lookup[np.ix_(i,i)]],ords)
    use=np.where(valid)[0];rows=[];rare=[]
    for g,m,agg in sets([sub[k]for k in use]):
        idx=use[m]
        for j,key in enumerate(labs):
            a,b,c=data[idx,j,:,0].T
            rows.append(add(dict(**g,arm=key),agg,dict(direct=a,pool=b,outside=c,vsDirect=c-a,vsInternal=c-b,
                vsCut=c-data[idx,2,2,0],vsEmb=c-data[idx,0,2,0],vsChance=c-.25,
                all4=data[idx,j,2,1]),{}))
    for i in use:
        for j,key in enumerate(labs):
            a,b,c=data[i,j,:,0];rare.append(dict(code=sub[i]['code'],arm=key,direct=a,pool=b,outside=c,all4=data[i,j,2,1]))
    for tag,r in [('comparison',rows),('candidates',rare)]:check41(d,tag+'.csv',r,store)
    pack(d,'reference.npz',dict(scores=data[valid],subjects=use),store)
if __name__=='__main__':
    spec=dict(SPEC,question="Follow up P4556 centered multiway gains. Each genus of >=6, sixteen fixed random orders and all circular windows of four scoring candidates; equal presentations of every plant, never count resampled windows as independent. Compare direct cosine, subtracting these four's means per form/prefix, and subtracting means of the remaining species only. Candidate pool fixed at four. Test opposite prefix and opposite register, including new focus. External reference set has no decision owners but still needs the genus and both naming forms for other plants. Must beat both direct and chance and cut in both panels for general support, no claim of autonomous centering.")
    calc(protocol('anchors',spec,['anchors'],[]),run)
