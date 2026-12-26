from p4634_score import *
def audit():
    check_write(F,1<<30)
    p=np.load(F/'readout.npz');z=p['z'];rr=read(F/'design.json')['rows']
    v,w=p['test'].ravel(),p['other'].ravel()
    f=np.array([o['group']for o in rr])
    L=np.array([o['length'][1]for o in rr])
    plan=read(F/'lock.json')
    m=np.array(plan['mean'])
    assert plan['time']<read(F/'test1/plan.json')['start']
    assert (p['y'][0,v].argmax(-1)==10).all()
    assert all(rr[i]['ids'][0]==rr[v[0]]['ids'][0] for i in v)
    raw=np.load(F/'test1/gr.npy');ix=read(F/'test1/audit.json')['ix']
    h=flat(raw[[ix.index(i)for i in v]])
    k=flat(raw[[ix.index(i)for i in w]])
    pred=np.load(F/'pred.npz')
    d=z[v,2]*z[v,5];eq=L[v]==9
    assert abs(z[v[eq],2]-z[v[eq],5]).max()<.002
    out=dict(align_flip=int(sum(d<0)),unequal=int(sum(~eq)),same_err=float(abs(z[v[eq],2]-z[v[eq],5]).max()),same=int(eq.sum()),same_gr=z[v[eq],2].tolist(),arm_mean_ci=[ci34(f[v],a) for a in z[v].T],other_mean_ci=[ci34(f[w],a) for a in z[w].T],cross_flip=int(sum(z[v,2]*z[w,2]<0)),allCorrect=[rr[j]['names'][1] for i in p['allpairs']if (p['ref'][i].argmax(-1)==[10,9]).all()for j in i])
    b=p['test'];mask=L[b[:,0]]==L[b[:,1]]
    a=np.where(mask)[0]*2
    co=h@k.T
    selfsim=co[a,a]+co[a+1,a+1]
    wrong=co[a,a+1]+co[a+1,a]
    y=z[v];x=z[w]
    def d2(u,t):return (y[u,2]-x[t,2])**2
    serr=(d2(a,a)+d2(a+1,a+1))*.5;swap=(d2(a,a+1)+d2(a+1,a))*.5
    out['repeat']=dict(N=len(a),family=len(set(f[v[a]])),hs14=ci34(f[v[a]],selfsim/2),wrong=ci34(f[v[a]],wrong/2),gap=ci34(f[v[a]],(selfsim-wrong)/2),win=int(sum(selfsim>wrong)),Ygain=relative(f[v[a]],serr,swap),Ywin=int(sum(serr<swap)))
    out['baselineSign']={key:(pred[key][v]*y>0).sum(0).tolist()for key in pred.files}
    out['local']=dict()
    for tf in [0,1]:
        ids=[j for j,r in enumerate(rr)if r['tag']=='local'and r['tf']==tf and not r['form']]
        c=z[ids,5].reshape(-1,6)
        out['local'][str(tf)]=float(np.ptp(c,axis=0).max())
    out['pairGap']=dict(same=float(np.corrcoef(y[a,2]-y[a+1,2],x[a,2]-x[a+1,2])[0,1]),stable=int(sum((y[a,2]-y[a+1,2])*(x[a,2]-x[a+1,2])>0)))
    out['alignGroups']={str(j):dict(n=int(sum(L[v]==j)),delta=np.mean(y[L[v]==j],0).tolist())for j in np.unique(L[v])}
    write(F/'audit.json',out)
if __name__=='__main__':audit()
