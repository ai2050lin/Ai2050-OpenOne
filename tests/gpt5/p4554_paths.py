"""Sensitivity of known color outputs to subject-specific suffix reads and scientific-list switches."""
from p4554_base import *
from p4554_dose import sets54
from p4554_routes import ARMS
def run(d,store):
    z=load54('routes');sel,items,_=cases54()
    n=len(sel);a=len(ARMS)
    require(np.array_equal(sel,z['sel']),'sample')
    x=z['score'][...,:11].astype(float).reshape(n,2,2,2,a,11)
    dlt=deltas(x);gold=np.array([v['gold']for v in items])
    y=classify(x);ok=y==gold[:,None,None,:,None]
    p=z['power'].astype(float);power=p.sum((0,4))
    require(np.array_equal(p[:12,:,:,9],p[:12,:,:,5])and not p[:12,:,:,8].any()and not p[12:28,:,:,9].any()and not p[28:,:,:,8].any(),'scope')
    rows=[];ca=[];shift=[];hits=[]
    for i,r,j in np.ndindex(n,2,a):
        ca.append(dict(pair=sel[i],reg=r,arm=ARMS[j],top=y[i,r,:,:,j].tolist(),gold=gold[i].tolist(),loss=sq(dlt[i,r,j]-dlt[i,r,0]),power=power[i,r,j]))
    for tag,m,agg in sets54(items):
        delta=dlt[m];err=delta-delta[:,:,:1]
        move=delta[:,1]-delta[:,0];b=sq(move[:,0])
        list0=sq(err[:,1,5]-err[:,0,5])
        for j,arm in enumerate(ARMS):
            rloss=sq(move[:,j]-move[:,0])
            a0=move[:,0];a1=move[:,j]
            shift.append(add(dict(**tag,arm=arm),agg,dict(cos=dot(unit(a0),unit(a1))),dict(R=(b-rloss,b),remaining=(sq(a1),b),parallel=(dot(a0,a1),b),vsList=(rloss,list0))))
        for r in range(2):
            natural=delta[:,r,0];s0=sq(natural);ex=sq(err[:,r]);z0=ok[m,r,:,:,0]
            for j,arm in enumerate(ARMS):
                actual=delta[:,r,j];z1=ok[m,r,:,:,j]
                row=dict(**tag,reg=r,arm=arm)
                rows.append(add(dict(row),agg,dict(cos=dot(unit(natural),unit(actual)),hit=z1.mean((1,2)),dose=power[m,r,j]),
                    dict(R=(s0-ex[:,j],s0),vsList=(ex[:,j],ex[:,5]),vsName=(ex[:,j],ex[:,4]),invert=(s0-sq(actual+natural),s0),parallel=(dot(natural,actual),s0))))
                hits.append(dict(**row,correct=int(z1.sum()),lost=int((z0&~z1).sum()),won=int((~z0&z1).sum()),changed=int((y[m,r,:,:,j]!=y[m,r,:,:,0]).sum()),all8=int(ok[m,:,:,:,j].all((1,2,3)).sum())))
    for key,arr in [('sensitivity',rows),('shift',shift),('cases',ca),('behavior',hits)]:check41(d,key+'.csv',arr,store)
    pack(d,'effects.npz',dict(contrast=dlt,top=y,gold=gold),store)
if __name__=='__main__':
    calc(protocol('paths',dict(SPEC,analysis="R=1-normalized squared contrast error relative zero prediction, inversion vs negative, parallel slope and response to list form, separately. Ratio of squared damage from partial vs full list exchange. No additive interpretation. Exclude off-diagonal non-identity from claims of selecting. Carry perturbation sizes."),['paths','dose','repair','routes'],['routes']),run)
