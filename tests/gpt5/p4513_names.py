"""Cross names separately. Both species always see the identical absolute A, B donors."""
from p4513_base import *
NR13=BASE13/'names'
def crossed(w,target):
    # genus, receiver species, receiver name, absolute donor name, channels
    z=w.reshape(85,2,2,32,-1)
    lo,hi=target
    t=np.empty((85,2,2,2,z.shape[-1]))
    for r in range(2):
        for d in range(2):
            shift=24*(r^d)
            t[:,:,r,d]=z[:,:,r,shift+hi]-z[:,:,r,shift+lo]
    t[:,1]*=-1
    return t
def name_metrics(q,x,ok):
    n=norm(x);rx=n-.5*norm(x-x[:,::-1]);dx=n-.5*norm(x-x[:,:,::-1])
    alias=x[:,0,0];second=x[:,1,1]
    c=concord(q,alias,second)
    r0=ratio(rx,n,fam(q));d0=ratio(dx,n,fam(q));gap=ratio(rx-dx,n,fam(q))
    same=x.mean((1,2),keepdims=True)
    r=x.mean(2,keepdims=True)-same;d=x.mean(1,keepdims=True)-same
    pieces=[4*norm(same),2*norm(r),2*norm(d),norm(x-same-r-d)]
    eq(sum(pieces),n)
    return dict(receiver=r0,donor=d0,advantage=gap,both=c,stable=[float(u[ok].sum()/n[ok].sum()) for u in (rx,dx)],
                components=[float(v.sum()/n.sum()) for v in pieces],receiverPass=bool(r0[0]>.3 and r0[1]>0),
                donorPass=bool(d0[0]>.3 and d0[1]>0),separate=bool(gap[0]>=.10 and gap[1]>0),
                reverse=bool(gap[0]<=-.10 and gap[2]<0)),n,rx,dx
def analyze(q,log):
    result={};cases=[];summary=[];native={}
    ok=jt.rowsets(q);need(ok.sum()==21,'subset')
    prior=read(ID12/'local'/'conclusion.json')['panels']
    for i,(key,j,a,space,whole,w) in enumerate(panels(D13)):
        for test,ids in [('T',(1,3)),('V',(1,4)),('KV',(1,5)),('K',(4,5))]:
            y=crossed(w,ids)
            for what,x in [('U',y[:,1]-y[:,0]),('S',y.mean(1))]:
                r,n,rx,dx=name_metrics(q,x,ok)
                tag=key+'_'+test+'_'+what
                if key.startswith('native'):native[tag]=x
                else:r['precision']=concord(q,native[tag.replace('tail32','native')],x)
                result[tag]=r
                if space in ['ten','unit9998'] and test=='T' and what=='U':
                    eq(r['both'],prior[key]['alias'])
                summary.append(dict(panel=key,test=test,part=what,receiver=r['receiver'][0],donor=r['donor'][0],both=r['both'][0],
                    receiverLower=r['receiver'][1],donorLower=r['donor'][1],gap=r['advantage'][0],gapLower=r['advantage'][1],
                    receiverPass=r['receiverPass'],donorPass=r['donorPass'],separate=r['separate'],reverse=r['reverse']))
                if space=='ten' and test=='T':
                    for g in range(85):
                        cases.append(dict(case=tag+'_'+str(g),family=fam(q)[g],known=bool(ok[g]),den=n[g],receiver=rx[g],donor=dx[g]))
        if i%8==7:log(key,i+1,64)
    return dict(panels=result),cases,summary
if __name__=='__main__':step13(NR13,analyze,'Name factorial per plan. C pools both names on opposite axis. U=B minus A receiver, S=their mean. T=E27-E25 primary. KV, V and marginal K secondary. Preserve matched-name P4512 C.')
