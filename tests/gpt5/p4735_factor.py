"""Inspect all six on/off switches relative to the no-dose path. Full path = 63."""
from p4735_score import *
import math
def factors():
    d=R/'glm';doc=read(R/'glm.json');rows=doc['rows']
    y=np.load(d/'factor.npz')['logits'].astype(float)
    m=align(y,3)
    delta=m[:,1::2]-m[:,::2]
    full=np.load(R/'glm_endpoint.npz')
    assert abs(delta[-1]-full['s']).max()<.01
    sgn=stable(delta.transpose(1,0,2))
    phi=np.zeros((6,2,len(rows)))
    for j in range(6):
        for k in range(64):
            if not k&(1<<j):phi[j]+=(delta[k|(1<<j)]-delta[k])/(math.comb(5,k.bit_count())*6)
    assert abs(phi.sum(0)-(delta[-1]-delta[0])).max()<1e-7
    np.savez(R/'shapley.npz',phi=phi,delta=delta,sgn=sgn)
    # least-cardinality sets restoring positive direction at both doses
    def mins(i):
        masks=[k for k in range(64)if sgn[k,i]>0]
        return [k for k in masks if k.bit_count()==min(v.bit_count()for v in masks)]
    both=full['ok'].reshape(-1,4)[:,[0,3]].all(1)
    rec={}
    for label,groups in [('new',np.arange(320)),('both',np.flatnonzero(both[:320])),('anchors',np.arange(320,323)),('ctrl',np.arange(323,332))]:
        ix=(4*groups[:,None]+np.arange(4)).flatten()
        tab={}
        for k in [0,21,42,63,3,12,48]+[63^(1<<i)for i in range(6)]:
            signs=sgn[k,ix].reshape(-1,4)
            tab[k]=dict(positive=(signs>0).sum(0).tolist(),negative=(signs<0).sum(0).tolist(),flip=int((signs[:,0]*signs[:,3]<0).sum()),high_mean=delta[k,1,ix].reshape(-1,4).mean(0).tolist())
        rec[label]=tab
    pos=np.flatnonzero(sgn[63]>0);reverse=np.flatnonzero((sgn[63].reshape(-1,4)[:,0]*sgn[63].reshape(-1,4)[:,3])<0)
    rec['pairs']=[dict(name=rows[4*i]['name'],group=int(i),s=sgn[63,i*4:i*4+4].tolist(),both=bool(both[i])) for i in reverse]
    # Post-hoc sensitivity to competitor set. Retain the registered endpoint above.
    v=y[-1,1::2]-y[-1,::2]
    rivals=np.delete(v,3,axis=-1)
    loo=v[:,:,3,None]-(rivals.sum(-1,keepdims=True)-rivals)/9
    rec['competitors']=[]
    for i in sorted(set(pos.tolist()+[int(k*4)for k in reverse])):
        rec['competitors'].append(dict(i=i,name=rows[i]['name'],raw_gray=v[:,i,3].tolist(),
            gray_black=(v[:,i,3]-v[:,i,0]).tolist(),rivals_below=(v[:,i,3,None]>rivals[:,i]).sum(1).tolist(),
            leave_one_out=loo[:,i].tolist(),min_loo=loo[:,i].min(1).tolist(),max_loo=loo[:,i].max(1).tolist()))
    rec['positive']=[]
    rec['sensitivity_posthoc']={}
    for tol in (.005,.01,.0125,.015,.02):
        b=np.where((delta>tol).all(1),1,np.where((delta<-tol).all(1),-1,0))
        rec['sensitivity_posthoc'][str(tol)]={k:dict(positive=int((b[k,:1280]>0).sum()),new_flip=int((b[k,:1280:4]*b[k,3:1280:4]<0).sum()),anchor_flip=int((b[k,1280:1292:4]*b[k,1283:1292:4]<0).sum()))for k in [21,42,55,63]}
    for i in pos:
        rec['positive'].append(dict(i=int(i),name=rows[i]['name'],frame=rows[i]['frame'],minimum=mins(i),necessary=[j for j in range(6)if sgn[63^(1<<j),i]<0],shapley=phi[:,:,i].tolist(),S={k:delta[k,:,i].tolist()for k in [0,21,42,63]},interaction=(delta[63,:,i]-delta[21,:,i]-delta[42,:,i]+delta[0,:,i]).tolist()))
    write(R/'factor_summary.json',rec)
    with (R/'factor.csv').open('w',encoding='utf8',newline='')as h:
        w=csv.writer(h);w.writerow(['row','name','frame','mask','low','high','stable'])
        for i,row in enumerate(rows):
            for k in range(64):w.writerow([i,row['name'],row['frame'],k,*delta[k,:,i],sgn[k,i]])
    print('new',rec['new'][63],'both',rec['both'][63],'anchors',rec['anchors'][63],'ctrl',rec['ctrl'][63])
    for j in [1283,1287,1291]:
        print(j,rows[j]['name'],sgn[63,j-3:j+1],np.round(delta[[0,21,42,63],1,j],4),np.round(phi[:,1,j],4),mins(j),[i for i in range(6) if sgn[63^(1<<i),j]<0])
if __name__=='__main__':factors()
