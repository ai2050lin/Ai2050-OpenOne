"""Measure dependence of identity transfer on list surface. Post-hoc, no fitting."""
from p4551_base import *
from p4551_measure import parts,sets,add,deltas,ARMS
from p4551_context import TAGS,context
def run(d,store):
    p=roster();items=p['items'];n=len(items)
    orig=np.load(D/'native/local/field.npz');extra=np.load(D/'context/local/field.npz')
    require(read(D/'context/local/repeat.json')==context(p)['repeat'],'context tags')
    t=[ARMS.index(k) for k in TAGS]
    s,fp,L,mass=parts(orig,n)
    y={'old':s[...,t,:11],'alone':extra['aloneS'][...,:11].reshape(n,2,2,2,6,11),'repeat':extra['repeatS'][...,:11].reshape(n,2,2,2,6,11)}
    y2={'old':fp[...,t,:],'alone':extra['aloneR'].reshape(n,2,2,2,6,11),'repeat':extra['repeatR'].reshape(n,2,2,2,6,11)}
    q={'old':L[...,t,:],'repeat':extra['qk'][...,0].astype(float).reshape(n,2,2,2,6,2,8).mean(-1)}
    units=np.load(D/'dose/local/dose.npz')['corrected'][:,[2,3,0,1]]
    for name in ['repeat','alone']:
        v=extra[name+'Dose']
        require(np.max(abs(v[:,:,:2]/units[:,:,:2]-1))<2.e-6,'independent dosage')
        require(np.max(abs(v[:,::2,2]/v[:,1::2,2]-1))<.025,'actual doses')
    require(np.array_equal(y['alone'][:,:,0],y['alone'][:,:,1]),'mirror')
    old=np.load(SRC50/'native/local/field.npz')
    require(np.array_equal(extra['aloneS'][:824,0,:11],old['aloneS'][:,0,:11]),'P4550 solo')
    gold=np.array([e['gold']for e in items]);rows=[];compare=[];absolute=[];examples=[]
    for mode,measure in [('native',y),('fpRead',y2)]:
        for name,v in measure.items():
            r0=deltas(v);hit=classify(v)==gold[:,None,None,:,None]
            if mode=='native':
                for i in [86,89]:
                    for j,a in enumerate(TAGS):
                        for r in [0,1]:
                            examples.append(dict(i=i,scene=name,arm=a,reg=r,top=classify(v[i,r,:,:,j]).tolist(),correct=int(hit[i,r,:,:,j].sum())))
            for tag,ix,agg in sets(items):
                for r in range(2):
                    contrast=r0[ix,r];err=sq(contrast-contrast[:,:1]);den=err[:,1]
                    for j,key in [(2,'X'),(4,'S')]:
                        success=hit[ix,r,:,:,j];opposite=hit[ix,r,:,:,j+1]
                        row=dict(**tag,mode=mode,scene=name,reg=r,arm=key,correct=int(success.sum()),wrong=int(opposite.sum()),natural=int(hit[ix,r,:,:,0].sum()),cut=int(hit[ix,r,:,:,1].sum()))
                        vals=dict(prefer=score49(err[:,j+1]-err[:,j]),rate=success.mean((1,2)))
                        ratios0=dict(gain=(den-err[:,j],den),gap=(err[:,j+1]-err[:,j],den))
                        rows.append(add(row,agg,vals,ratios0))
    sign=np.array([[1,-1],[-1,1]])
    for h,head in enumerate(['early','ctrl']):
        for tag,ix,agg in sets(items):
            for r in range(2):
                vals={}
                for name,v in q.items():
                    # score before averaging across orders vs average signed strength
                    D0=signed(v)[ix,r,:,h]
                    slot=score49(v[ix,r,:,:,:,h]*sign[None,:,:,None]).mean((1,2))
                    xs=D0[:,2]-D0[:,3];ss=D0[:,4]-D0[:,5]
                    vals[name]=(xs,ss,slot[:,2]-slot[:,3],slot[:,4]-slot[:,5])
                    for j,k in enumerate(TAGS):
                        row=dict(**tag,reg=r,head=head,scene=name,arm=k)
                        absolute.append(add(row,agg,dict(D=D0[:,j],rate=score49(D0[:,j]),slot=slot[:,j]),{}))
                x,s0,px,ps=vals['old'];xr,sr,pxr,psr=vals['repeat']
                record=dict(Xold=x,Xrepeat=xr,Sold=s0,Srepeat=sr,Xloss=x-xr,Srise=sr-s0,
                    switch=(x-xr)+(sr-s0),XslotLoss=px-pxr,SslotRise=psr-ps,slotSwitch=px-pxr+psr-ps)
                compare.append(add(dict(**tag,reg=r,head=head),agg,record,{}))
    for k,tab in [('color',rows),('head',absolute),('crossover',compare),('cases',examples)]:
        check41(d,k+'.csv',tab,store)
if __name__=='__main__':
    spec=dict(SPEC,additional='Post hoc test of copy confound. Xloss=(X-Y)old-(X-Y)repeat and Srise=(S-W)repeat-(S-W)old use continuous D. Confirm descriptive signs vs controls on 58 equal length, report paired sign-correct slots and alternative no list; natural donor source vectors recomputed and matched. Alone duplicates by order, count only rates for that scene.')
    calc(protocol('trials',spec,['measure','native','context','trials'],['context','native','dose']),run)
