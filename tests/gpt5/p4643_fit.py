from p4643_base import *
def pieces(rows,tag):
    p=np.array([[i,j] for i,r in enumerate(rows) for j in range(r[tag]['start'],r[tag]['end'])])
    return p.T
def fit43(names,ids,start,end,feat,tr,y,ii,jj):
    # Only token IDs, observable text and pre-intervention states enter features.
    n=len(names);w=np.flatnonzero(np.isin(ii,tr));ti=ii[w]
    b=y[:len(tr)];d=b[np.searchsorted(tr,ti)]-y[len(tr):]
    def c(x):return x.astype(float)-x.astype(float).mean(-1,keepdims=True)
    pred={}
    def solve(key,K,U):
        def sub(k,ix,v):
            k=k.cpu().numpy().astype(np.float64)
            k-=k[ix].mean(0);k-=k.mean(1,keepdims=True)
            a=k[ix];a.flat[::len(ix)+1]+=.1
            return v.mean(0)+k@np.linalg.solve(a,v-v.mean(0))
        pred[key+'_b']=sub(K,tr,c(b))
        pred[key+'_d']=sub(U,w,c(d))
    def gram(x,k):
        u=t.nn.functional.normalize(x.float(),dim=1);a=u@u[k].T
        return (a+a*a)*.5
    def expand(k):return k[ii][:,np.searchsorted(tr,ti)]
    L=end-start
    vec=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    word=np.array([j==end[i]-1 or vec.decode([ids[i][j+1]]).startswith(' ') for i,j in zip(ii,jj)])
    first=np.array([j==start[i] or vec.decode([ids[i][j]]).startswith(' ')for i,j in zip(ii,jj)])
    pos=np.stack([jj-start[ii],end[ii]-1-jj,L[ii],word*2,first*2],1)
    x=t.tensor(pos,device='cuda',dtype=t.float32)
    u=t.exp(-.5*t.cdist(x,x[w]).square())
    k=t.tensor(np.exp(-.5*(L[:,None]-L[tr])**2),device='cuda',dtype=t.float32)
    solve('pos',k,u)
    pred['mean_b']=np.tile(c(b).mean(0),(n,1));pred['mean_d']=np.tile(c(d).mean(0),(len(ii),1))
    tf=TfidfVectorizer(analyzer='char',ngram_range=(2,4),lowercase=False,use_idf=False,dtype=np.float32)
    a=tf.fit_transform([names[i] for i in tr])
    v=t.tensor((tf.transform(names)@a.T).toarray(),device='cuda')
    solve('char',v,(expand(v)+u)*.5)
    K=0;U=0
    for key,z in feat.items():
        piece,avg,tail,query=z
        k=(gram(avg,tr)+gram(tail,tr)+gram(query,tr))/3
        g=gram(piece,w);r=expand(k)
        h=(g+r+u+g*r+g*u+r*u)/6
        solve(key,k,h);K=K+k/len(feat);U=U+h/len(feat)
        s.log('fit '+key,66+list(feat).index(key))
    solve('joint',K,U)
    np.savez(s.out/'forecast.npz',**pred)
    write(s.out/'lock.json',dict(time=time.time(),hash=sha(s.out/'forecast.npz'),fit=sha(s.out/'fit.npy')))
    val=np.linalg.norm(pred['joint_d'],axis=1)
    return np.array([jj[k+np.argmax(val[k:k+l])]for k,l in zip(np.cumsum(L)-L,L)])

