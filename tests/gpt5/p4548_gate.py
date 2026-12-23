"""Separate sparse prediction failure into missed-unit and selected-amplitude SSE."""
from p4548_geometry import *
PM=ALTS+['both484','context484','contextFull','contextWrongK']
comparisons=[('s484',x) for x in ['full','row484','haar484','v484','dev484','both484']]+[
 ('context484',x) for x in ['s484','contextFull','contextWrongK']]+[('contextFull','full')]
def run(d,store):
    layout=layout42()
    X,raw,ix,u,j,ids,end,diff,same,tok=layout
    r,c,areas=region_data(layout)
    z=np.load(D/'joint/local/units.npz')
    require(np.array_equal(z['row'],r) and np.array_equal(z['pos'],c),'order')
    T=z['metrics'].astype(float);C=z['causal'].astype(float);B=z['B0'].astype(float)
    require(T.shape==(len(r),len(PM),8) and np.all(T[:,:,0]==B[:,:1]) and np.isfinite(T).all(),'metrics')
    require(np.all(T[~diff[r,c],:9,4]==0),'self equality')
    oracle=z['oracle']
    # Recheck actual recorded supports and signed values, ignoring zero ties.
    for name in ['s484','context484']:
        for v in ['','Val','Truth']:
            require(z[name+v].shape==oracle.shape,'top shape')
        idx=z[name].astype(int);pred=z[name+'Val'];truth=z[name+'Truth']
        orig=T[:,PM.index(name)]
        for a in np.array_split(np.arange(len(oracle)),60):
            hit=np.zeros((len(a),17408),bool);h=np.arange(len(a))[:,None];hit[h,oracle[a]]=1
            require(np.array_equal(np.sum(hit[h,idx[a]]&(pred[a]!=0),1),orig[a,5]),'overlap')
        require(np.allclose(sq(truth),orig[:,2],rtol=1.e-5) and np.allclose(sq(truth-pred),orig[:,3],rtol=1.e-5),'errors')
    count=np.full(len(r),256.)
    records=[];compare=[];actions=[]
    for rec,ab,take,agg in iterate(layout):
        a=pool(T,r,take,ab);b=pool(B,r,take,ab);cy=pool(C,r,take,ab)
        n=pool(count,r,take,ab)
        if np.min(agg([b[:,0],b[:,1]]))<=0:continue
        stats={}
        for i,key in enumerate(PM):
            e,loss,sel,amp,pr,hit,proj,nz=a[:,i].T
            row=dict(**rec,arm=key)
            ratios(row,agg,hit=(hit,n),fill=(nz,n),dense=(e-loss,e),sparse=(sel-amp,e),
                omitted=(e-sel,e),amplitude=(amp,e),projection=(proj,e))
            stats[key]=[hit,sel-amp,e-loss];records.append(row)
        for i,key in enumerate(ARMS48[18:]):
            zl,hl,power=cy[:,i].T
            e,h=b.T;row=dict(**rec,arm=key)
            ratios(row,agg,gate=(e-zl,e),hidden=(h-hl,h),power=(power,e))
            actions.append(row)
        for x,y in comparisons:
            hg,sg,dg=np.stack(stats[x])-np.stack(stats[y])
            row=dict(**rec,arm=x,control=y)
            ratios(row,agg,hit=(hg,n),sparse=(sg,b[:,0]),dense=(dg,b[:,0]))
            compare.append(row)
    examples=[]
    for t in np.flatnonzero((ids[r]==1010)&(ids[r^1]==4458)):
        for i,key in enumerate(PM):
            e,loss,sel,amp,pr,hit,proj,nz=T[t,i]
            examples.append(dict(pos=c[t],ID=tok[r[t],c[t]],other=tok[r[t]^1,c[t]],arm=key,hit=int(hit),energy=e,sparse=(sel-amp)/e if e else '',dense=1-loss/e if e else ''))
    for k,v in [('gates',records),('gain',compare),('causal',actions),('example',examples)]:check41(d,k+'.csv',v,store)
    print(len(records),len(compare),len(actions),len(examples))
if __name__=='__main__':
    calc(protocol('gate',dict(SPEC48,metrics='oracle overlap among 256 slots with abstentions for zero predictions; dense and sparse product R vs ZW-ZP; omission and on-support signed amplitude SSE; causal R vs W with P baseline. Sum position totals before direction and genus averaging.'),['geometry','gate'],['basis','joint','geometry']),run)
