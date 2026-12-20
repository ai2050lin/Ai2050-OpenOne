"""Verify prediction endpoints and fit quality for B0, keeping B and C disjoint."""
from p4544_scores import report
from p4544_predict import *
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    root=D/'predict/local';frame=SRC43/'frame/local'
    z=np.load(root/'intervene.npz');ref=np.load(frame/'intervene.npz')
    for k in ['native','V28','V30']:require(np.array_equal(z[k][:,4],ref[k][:,7]),k)
    for k in ['hs12.npy','h40.npy']:
        require(np.array_equal(np.load(root/k,mmap_mode='r')[:,0],np.load(frame/k,mmap_mode='r')[:,7]),k)
    units=np.load(root/'units.npz');qual=units['quality'].astype(float);feat=units['feat'].astype(float)
    row,pos=units['row'],units['pos'];a,b,c=masks(diff,same)
    require(np.array_equal([row,pos],np.where(diff|same)) and np.allclose(qual[:,0],np.load(frame/'units.npz')['quality'][:,1,:5]),'frame')
    require(np.isfinite(feat).all() and np.isfinite(qual).all(),'finite')
    starts=(diff|same).argmax(1)
    pool=[];gain=[];detail=[]
    def scatter(x):
        y=np.zeros((len(ids),*x.shape[1:]))
        np.add.at(y,row,x)
        return y
    for name,g in [('B',b),('C',c),('B2plus',b),('C2plus',c),('Aafter',a)]:
        s=g[row,pos].copy()
        if 'plus'in name:s&=pos>=starts[row]+2
        if name=='Aafter':s&=pos>starts[row]
        F=scatter(s[:,None,None]*feat)
        Z=scatter(s[:,None,None]*qual)
        for rec,ab,agg in cohorts(m,ix,raw):
            count=(s&np.isin(row,ab)).sum()
            if count<20:continue
            r=dict(**rec,part=name,locations=int(count))
            Q=Z[ab].mean(1).transpose(1,2,0);f=F[ab].mean(1).transpose(1,2,0)
            E=Q[0,0];fE=f[0,1]
            if not (agg([E,fE])>0).all():continue
            recov=Q[:,2]-Q[:,3]
            for i,label in enumerate(METHODS):
                rr=dict(**r,model=label)
                ratios(rr,agg,R=(recov[i],E),full=(E-Q[i,1],E),logZ=(fE-f[i,0],fE))
                if i in [1,2,3,4] and (agg([f[i,5]])>0).all():ratios(rr,agg,edge=(f[i,5]-f[i,4],f[i,5]))
                else:rr.update(edge='',edgeLo='',edgeHi='')
                pool.append(rr)
                if i!=2:
                    vg=dict(**r,control=label)
                    ratios(vg,agg,gain=(recov[2]-recov[i],E))
                    gain.append(vg)
    for i in np.flatnonzero((ids[row]==1010)&(ids[row^1]==4458)):
        for j0,label in enumerate(METHODS):
            r=qual[i,j0]
            detail.append(dict(qid=1010,pos=pos[i],token=tok[row[i],pos[i]],model=label,R=(r[2]-r[3])/r[0],prMass=feat[i,j0,3]/40,meanMassErr=feat[i,j0,2]/40))
    for name,v in [('accuracy',pool),('selection',gain),('sedge',detail)]:check41(d,name+'.csv',v,store)
    report(d,store,'predict',NAMES,[(6,j) for j in [4,5,7,8,9,10,11,12,13]]+[(14,15),(9,4),(11,4),(12,4)])
if __name__=='__main__':
    calc(protocol('accuracy',dict(SCOPE44,estimate=DESIGN),['driver','learn','fit','predict','accuracy','scores'],['predict']),run)
