"""P4738 analysis. Recompute predictions from old labels and early features; test no joint input."""
from p4738_panel import *
import json
axes=['semantic','permuted','gate','up']
def sq(y):return np.sum(y*y,axis=-1)
def gain(y,x):return float(1-np.sum((y-x)**2)/np.sum(y**2))
def ci(x):
    x=x.reshape(288,2).mean(1);ix=np.random.default_rng(4738).integers(288,size=(10000,288))
    return [float(x.mean())]+np.quantile(x[ix].mean(1),[.025/12,1-.025/12]).tolist()
def calc(y):
    a,b,c,d=np.moveaxis(y,-1,0)
    return np.stack([c*b,a*d,c*b+a*d],-1)
def score(tag,fp):
    d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows']
    for k,v in read(R/'seal.json').items():assert sha(ROOT/k)==v,k
    for k,v in read(d/'done.json').items():assert sha(d/k)==v,k
    for k in ['train','early','three']:assert read(d/(k+'.json'))['sha']==sha(d/(k+'.npz'))
    mt=[(d/p).stat().st_mtime_ns for p in ['train.json','early.json','three.json','map.npz','scores.npz']]
    assert mt==sorted(set(mt))
    def load(f):return np.load(d/(f+'.npz'))
    tr=load('train');e=load('early');f=load('three');m=load('map');s=load('scores');q=load('rows_split');a=load('axes')
    labels=read(d/'arms.json');idx=int(m['j']);z=m['z'][:,:,idx].astype(float);gu=m['gu'].astype(float)
    assert a['idx'][idx]==dict(qwen=9998,glm=8436,llama=7726)[tag]
    checks=read(d/'audit.json')
    V=a['natural'].astype(float).reshape(288,2,-1).mean(1)
    y=np.array([r['gold']for r in doc['train'][::2]])
    v=V[y==9].mean(0)-V[y==0].mean(0)
    checks['axis']=float(abs(v/np.linalg.norm(v)-a['v'][0]).max())
    checks['three']=float(abs(calc(f['edge'].astype(float))-f['value']).max())
    checks['z']=float(abs(z-gu.prod(-1)).max())
    edges=(gu[2:10]-gu[1]).transpose(1,0,2).reshape(576,4,4)
    checks['edges']=float(abs(edges-f['edge']).max())
    td=tr['delta'].astype(float);test=np.arange(0,576,23)
    for k in ['0','8','14']:
        pred=krr(tr['hs'+k].astype(float),td.reshape(576,-1),e['hs'+k][:,test].astype(float)).reshape(-1,4,4)
        checks[k]=float(abs(e['p'+k][test]-pred).max())
        checks[k+'C']=float(abs(calc(pred)-e['c'+k][test]).max())
    assert max(checks.values())<.01
    gold=np.array([r['gold']for r in rows]);l=s['logits'].astype(float);top=s['tokens'][:,:,0];win=l.argmax(-1)
    assert l.shape==(len(labels),576,11) and np.isfinite(l).all()and np.isfinite(s['kl']).all()
    ok=(win[0]==gold)&(np.sort(l[0])[:,-1]>np.sort(l[0])[:,-2])
    both=ok.reshape(288,2).all(1).repeat(2)
    first=top[0]==np.array([doc['cols'][h][0]for h in gold])
    Y=l-l.mean(-1,keepdims=True);E=sq(Y-Y[10]);li=labels.index
    Z=z[10]+z[1]-z[2]-z[3];A,B,C=f['value'][:,0].astype(float).T
    pred=e['c14'][:,0,2];avg=calc(td)[:,0,2].mean()
    comp=[ci(Z*Z-(A-Z)**2),ci((A-Z)**2-(C-Z)**2),ci(Z*Z-(pred-Z)**2),ci(E[li('J_both')]-E[li('both14')])]
    passes=[bool(h[1]>0 and b)for h,b in zip(comp,[gain(Z,A)>=.5,gain(Z,C)>0,gain(Z,pred)>gain(Z,avg),True])]
    proj=q['projection'].astype(float)
    def auc(x):
        diff=x[gold==9,None]-x[None,gold==0]
        return float((np.mean(diff>0)+.5*np.mean(diff==0)))
    res=dict(tag=tag,unit=int(a['idx'][idx]),checks=checks,primary=comp,passes=passes,auc=[auc(x)for x in proj.T],bw=[int(sum(gold==c))for c in [9,0]],axes=(a['v']@a['v'].T).tolist(),sets={})
    for kind,ix in dict(all=np.ones(576,bool),both=both,first=np.arange(576)%2==0,second=np.arange(576)%2==1,added=np.array([r['source']=='p4738_material'for r in rows])).items():
        b=dict(n=int(ix.sum()),ok=int(ok[ix].sum()),first=int(first[ix].sum()),axis={},early={},clamp={},rescue={})
        for j,name in enumerate(axes):
            k=2+2*j;target=(z[10]+z[1]-z[k]-z[k+1])[ix]
            est=f['value'][ix,j].astype(float)
            ig=gu[10]+gu[1]-gu[k]-gu[k+1]
            joint=gu[k]+gu[k+1]-gu[1]
            curv=(ig[:,0]*joint[:,1]+ig[:,1]*joint[:,0]+ig.prod(-1))[ix]
            assert np.max(abs(target-est[:,2]-curv))<.01
            energy=target@target
            b['axis'][name]=dict(energy=float((q['alpha'][ix,j]**2).sum()/(q['norm'][ix]**2).sum()),
                rms=float(np.sqrt(energy/len(target))),A=gain(target,est[:,0]),B=gain(target,est[:,1]),C=gain(target,est[:,2]),
                wrong=gain(target,f['wrong'][ix,j,2]),main=float(energy/np.sum((z[k:k+2,ix]-z[1,ix])**2)),
                components=(np.c_[est[:,:2],curv].T@target/energy).tolist(),maxShare=float((target**2).max()/energy),
                vsadd=[float(1-E[li(name+n),ix].sum()/E[li(name+'add'),ix].sum())for n in 'ABC'])
        for k in ['0','8','14']:
            h=edges[ix,0];u=e['p'+k][ix,0];mean=e['mean'][0];base=mean[:2]+mean[2:]
            G,U=(h[:,:2]+h[:,2:]).T;pg,pu=(u[:,:2]+u[:,2:]).T
            joint=gu[10,ix]-gu[1,ix]
            b['early'][k]=dict(vsMean=[gain(h[:,c]-mean[c],u[:,c]-mean[c])for c in range(4)],
                joint=[gain(joint[:,c]-base[c],val-base[c])for c,val in enumerate([pg,pu])],
                sign=[float(np.mean(val*joint[:,c]>0))for c,val in enumerate([pg,pu])],
                A=gain(Z[ix],e['c'+k][ix,0,0]),C=gain(Z[ix],e['c'+k][ix,0,2]),avg=gain(Z[ix],avg))
        inter=Y[10]-Y[2]-Y[3]+Y[1]
        b['interaction']=float(sq(inter[ix]).sum()/sq(Y[2:4,ix]-Y[1,ix]).sum())
        for name in ['gate','up','both','act','group','activity']:
            k,r,j=[li(x+'_'+name)for x in ['semanticP','semanticR','J']]
            b['clamp'][name]=dict(drop=gain(inter[ix],inter[ix]-(Y[j]-Y[k]-Y[r]+Y[1])[ix]),E=float(E[j,ix].mean()),
                                    color=int((win[j,ix]!=win[10,ix]).sum()),token=int((top[j,ix]!=top[10,ix]).sum()))
        for name in ['J_both','both0','both8','both14','bothmean','bothwrong','boththree','g14','u14','gthree','uthree','true','nat','0']:
            k=li(name);c=li('J_both');wrong=win[c]!=win[10];miss=win[k]!=win[10]
            b['rescue'][name]=dict(E=float(E[k,ix].mean()),gain=float(1-E[k,ix].sum()/E[c,ix].sum()),
               saved=int(sum(ix&wrong&~miss)),hurt=int(sum(ix&~wrong&miss)),token=int(sum(ix&(top[k]!=top[10]))))
        res['sets'][kind]=b
    write(R/(tag+'_results.json'),res)
    if fp:
        for i,row in enumerate(rows):
            fp.write(json.dumps(dict(model=tag,i=i,**row,truth=Z[i],A=A[i],B=B[i],C=C[i],early=pred[i],
                gateUp=gu[[1,2,3,10],i].tolist(),result={name:[int(top[h,i]),int(win[h,i]),float(E[h,i]),float(s['kl'][h,i])]for h,name in enumerate(labels)}),ensure_ascii=False)+'\n')
    print(tag,passes,len(labels),max(checks.values()),res['auc'])
if __name__=='__main__':
    if len(sys.argv)>1:score(sys.argv[1],None)
    else:
        with (R/'case_results.jsonl').open('w',encoding='utf8')as fp:
            for tag in MODELS:score(tag,fp)
