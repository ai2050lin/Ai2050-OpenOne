"""Effect of live changed-position inputs to C after initial clearing. Distinguish target W from regeneration."""
from p4544_scores import strata,states,report
from p4544_rebuild import *
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    a,b,c=masks(diff,same)
    root=D/'rebuild/local';old=D/'routes/local'
    z=np.load(root/'intervene.npz');ref=np.load(old/'intervene.npz')
    row=np.flatnonzero(~c.any(1))
    for key in ['hs12.npy','h40.npy']:
        current=np.load(root/key,mmap_mode='r');prev=np.load(old/key,mmap_mode='r')
        for i,j0 in [(0,3),(1,16)]:require(np.array_equal(current[:,i],prev[:,j0]),'copy '+key)
    measures={}
    def feat(x):
        live=x[:,4:5]-x[:,6:7]
        cur=x-x[:,6:7]
        return np.stack([sq(cur-live),sq(cur),dot(cur,live)],-1)
    for mode in ['native','read','V28','V30']:
        y=z[mode]
        if mode!='read':require(np.array_equal(y[:,[4,5]],ref[mode][:,[7,20]]),'replay '+mode)
        require(np.all(y[row,4:]==y[row,4:5]),'absent C')
        measures[mode]=feat(center(y[:,:,:11].astype(float))if mode in ['native','read'] else unpack(y))
    measures['hs12']=np.concatenate([feat(x) for x in states(root,'hs12')])
    extra=np.load(root/'conditional.npy')
    require((extra[:,:,4,0]==0).all() and (extra[:,:,6,1]==0).all(),'anchors')
    require((z['traces'][:,:,1,6,1]==0).all() and (extra[:4,:,5,1]==0).all(),'C silence')
    for l in range(2,12):measures['C'+str(l)]=extra[l-1].astype(float)
    stats=[];delta=[]
    for rec,ab,agg in strata(m,ix,raw,c.any(1)):
        if rec['where']!='C':continue
        for mode,M in measures.items():
            err,eng,pr=M[ab].mean(1).transpose(2,1,0)
            E=err[6]
            if not (agg([E])>0).all():continue
            for j0 in range(4,16):
                rr=dict(**rec,arm=NAMES[j0],mode=mode)
                ratios(rr,agg,R=(E-err[j0],E),signed=(pr[j0],E),energy=(eng[j0],E))
                stats.append(rr)
            for i,k in [(9,8),(11,10),(7,5),(12,13),(13,14),(7,12),(4,15),(4,7)]:
                rr=dict(**rec,first=NAMES[i],control=NAMES[k],mode=mode)
                ratios(rr,agg,gain=(err[k]-err[i],E))
                delta.append(rr)
    check41(d,'conditional.csv',stats,store);check41(d,'delta.csv',delta,store)
    report(d,store,'rebuild',NAMES,[(4,6),(4,5),(9,8),(11,10),(7,5),(4,15)])
if __name__=='__main__':
    calc(protocol('regen',dict(SCOPE44,inputs=DESIGN),['driver','rebuild','regen','scores'],['rebuild']),run)
