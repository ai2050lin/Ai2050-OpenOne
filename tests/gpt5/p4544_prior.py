"""Earlier-name effect relative to a recipient context, including interaction and controls."""
from p4544_scores import *
from p4544_routes import SPEC,ARMS44
def run(d,store):
    root=D/'routes/local'
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    a,b,c=masks(diff,same)
    z=np.load(root/'intervene.npz');q=np.load(root/'units.npz');row,pos=q['row'],q['pos']
    require(np.array_equal([row,pos],np.where(diff|same)),'positions')
    mass=q['mass'].astype(float);v=mass[...,0,:];w=mass[...,1,:]
    require((np.isfinite(mass)).all(),'mass')
    # With identical self logits the self-probability rescales by exp(-delta logZ).
    gap=w[...,0]-v[...,0];eps=np.abs(v[...,2]*np.exp(-gap)-w[...,2])
    require(eps.max()<.0001,'normalization')
    stats=[];tests=[];mix=[];ex=[]
    def pool(x):
        y=np.zeros((len(ix),*x.shape[1:]))
        np.add.at(y,row,x)
        return y
    measure0={}
    for k in ['hidden','mlp']:
        y=q[k].astype(float)
        for label,mask0 in [('B',b),('C',c)]:
            measure0[k+label]=pool(mask0[row,pos,None,None]*y)
        require((y[~(b|c)[row,pos]]==0).all(),'future leak')
    for key in ['native','read','V28','V30','hs12']:
        def features(x):
            base,K,V,W=[x[:,j]for j in [16,17,18,1]]
            cur=np.stack([base,K,V,W],1)-base[:,None]
            target=W-base
            return np.stack([sq(cur-target[:,None]),sq(cur),dot(cur,target[:,None])],-1)
        if key=='hs12':measure0[key]=np.concatenate([features(x)for x in states(root,key)])
        else:
            x=unpack(z[key])if key[0]=='V' else center(z[key][:,:,:11].astype(float))
            measure0[key]=features(x)
            if key=='native':
                require(np.array_equal(x[~c.any(1),1],x[~c.any(1),7]) and np.array_equal(x[~c.any(1),1],x[~c.any(1),13]),'no C')
                require(np.array_equal(x[~b.any(1),1],x[~b.any(1),8]),'no B')
                require(np.array_equal(x[~(c|b).any(1),1],x[~(c|b).any(1),16]),'only A')
    for rec,ab,agg in strata(m,ix,raw,c.any(1)):
        enabled=np.isin(row,ab)
        for label,mask0 in [('A',a),('B',b),('C',c)]:
            take=enabled&mask0[row,pos]
            if not take.any():continue
            stats.append(dict(**rec,part=label,count=int(take.sum()),deltaLogZMeanAbs=np.abs(gap[take]).mean(),
                deltaSelfAbs=np.abs((w-v)[take,:,2]).mean(),donorPrior=w[take,:,1].mean(),donorSelf=w[take,:,2].mean(),
                massError=eps[take].max()))
        for key,meas in measure0.items():
            err,eng,dot0=meas[ab].mean(1).transpose(2,1,0);e=err[0]
            if not (agg([e])>0).all():continue
            rr=dict(**rec,mode=key)
            ratios(rr,agg,K=(e-err[1],e),V=(e-err[2],e),Vgain=(err[1]-err[2],e),Kproj=(dot0[1],e),Vproj=(dot0[2],e))
            tests.append(rr)
        for key in ['native','read']:
            y=center(z[key][:,:,:11].astype(float))
            def add(tag,partial,target,ref):
                err=sq(partial-target)[ab].mean(1)
                scale=sq(target-ref)[ab].mean(1)
                if not (agg([scale])>0).all():return
                rr=dict(**rec,mode=key,rule=tag)
                ratios(rr,agg,R=(scale-err,scale))
                mix.append(rr)
            F=y[:,0];W=y[:,1]
            for tag,i in [('start',4),('read',10)]:
                A,B,C,AB,AC,BC=[y[:,i+j]-F for j in range(6)]
                add(tag+'singles',F+A+B+C,W,F)
                add(tag+'pairs',F+AB+AC+BC-A-B-C,W,F)
                add(tag+'AB_C',F+AB+C,W,F)
            add('K_V',y[:,17]+y[:,18]-y[:,16],W,y[:,16])
    for r in np.flatnonzero((ids[row]==1010)&(ids[row^1]==4458)):
        ex.append(dict(qid=1010,pos=pos[r],token=tok[row[r],pos[r]],prior=w[r,:,1].mean(),own=w[r,:,2].mean(),
             logZdiff=np.abs(gap[r]).mean(),Kerr=q['hidden'][r,1,0],Verr=q['hidden'][r,2,0],error=q['hidden'][r,0,0]))
    for key,ls in [('prior',stats),('keyvalue',tests),('add',mix),('example',ex)]:check41(d,key+'.csv',ls,store)
    print('max mass check',eps.max(),'counts',len(tests),len(mix))
if __name__=='__main__':
    calc(protocol('prior',dict(SCOPE44,inputs=SPEC,formula='W-current as denominator. K alone or V alone, and sum of one-factor increments. Position subsets use W-F. No labels.'),['driver','routes','scores','prior'],['routes']),run)
