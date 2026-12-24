"""Position and matched template audit, computed on saved factors only."""
from p4609_score import *
def diagnose(tag,g,a):
    d=read(R/(tag+'.json'));gg=R/g
    s=np.load(gg/'predict.npz');k=s['metrics'][:,:,0]
    with np.load(gg/'factors.npz')as z:u=z['a'][:,0].astype('d');v=z['b'][:,0].astype('d')
    y=np.load(gg/'base.npy')[:,0];post=np.load(R/a/'edit.npz')['after'][:,0]
    rec=[];terms=[];err=[]
    for i,pair in enumerate(d['pairs']):
        new=pair['new']
        def margin(x):return x[...,new]-np.delete(x,new,axis=-1).max(-1)
        old=y[i].argmax(-1)
        ok=bool((old[[0,1,3,4,6,7,9,10]]==pair['gold']).all())
        for side in [0,1]:
            t,n=f[side],f[1-side];q=t[0]
            inc=margin(post[i,side])-margin(y[i])
            flip=post[i,side].argmax(-1)!=old
            for label,idx in [('same',n[:1]),('alt',n[1:3]),('false',n[3:]),('true',t[3:]),('leaf',leaf)]:
                for j in idx:
                    A,D,An,Dn=k[i,2:6,q,j].tolist()
                    gain=float(inc[q]);drift=float(inc[j])
                    rec.append(dict(i=i,side=side,row=j,target=pair['ab'][side]['id'],eligible=ok,role=label,A=A,D=D,An=An,Dn=Dn,gain=gain,delta=drift,flip=int(flip[j]),K=float(s['pred'][i,0,side,j]),probe=int(A>=.8 and gain>=3 and abs(drift)<=.2*gain and not flip[j])))
            def region(j):
                row=d['rows'][i*16+j]
                pos=np.arange(u.shape[2])
                return np.stack([pos<row['start'],(pos>=row['start'])&(pos<row['end']),(pos>=row['end'])&(pos<len(row['ids']))]).astype('d')
            # Stored b is 6*g_back/||g||². Undo the receiver factor only.
            gain_d=k[i,0,n[0],n[0]]/6
            ac=u[i,side]@u[i,1-side].T
            ds=v[i,side]@v[i,1-side].T*gain_d
            term=ac*ds
            p,r=region(q),region(n[0])
            nine=p@term@r.T
            err.append(float(abs(nine.sum()-s['pred'][i,0,side,n[0]])))
            terms.append(dict(i=i,side=side,nine=nine.tolist(),positive=float(term[term>0].sum()),negative=float(term[term<0].sum()),cancel=float(1-abs(term.sum())/abs(term).sum())))
    assert max(err)<.001
    with (R/(tag+'-edges.csv')).open('w',encoding='utf-8-sig',newline='')as file:
        w=csv.DictWriter(file,fieldnames=rec[0].keys());w.writeheader();w.writerows(rec)
    write(R/(tag+'-nine.json'),terms)
    result=dict(maxError=max(err),meanTerms=np.mean([t['nine']for t in terms],0).tolist(),cancel=avg([t['cancel']for t in terms]))
    for key in ('same','alt','true','false','leaf'):
        rr=[v for v in rec if v['role']==key]
        result[key]=dict(n=len(rr),hits=sum(v['probe']for v in rr),high=sum(v['A']>=.8 for v in rr),flips=sum(v['flip']for v in rr),
            eligibleHits=sum(v['probe'] for v in rr if v['eligible']),eligibleHigh=sum(v['A']>=.8 for v in rr if v['eligible']),
            mean={c:avg([v[c]for v in rr])for c in ['A','D','An','Dn','delta','K']},
            corr={c:rho([v[c]for v in rr],[v['delta']for v in rr]) for c in ['A','D','An','Dn','K']})
    return result
if __name__=='__main__':
    check_write(R,2**23)
    for tag,g,a in [('glm','gg1','ga1'),('qwen','qg2','qa1')]:
        if (R/a/'done.json').exists():
            r=diagnose(tag,g,a)
            write(R/(tag+'-diag.json'),r);print(tag,r['same'],r['meanTerms'],r['cancel'])
