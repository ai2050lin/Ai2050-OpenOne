"""After joint, separate a shared instruction from susceptibility of each receiver."""
from p4512_response import *
ID12=BASE12/'specificity'
AUD='9d972e5977a5d9f1b602c0582e57b998417364c6186ca19df2dc8d7fecc37c66'
def specid():
    need(file_sha(BASE12/'audit.json')==AUD,'predecessor')
    return dict(phase=4512,source=AUD,source2=file_sha(JD/'index.json'),purpose='Post hoc. Do two same-flower congener recipients use a fixed B minus A donor contrast in the same way? Does the response uniquely identify receiver species or just change by a common output gain? No new GPU or claims of blindness.',
        question='E27 minus E25 on fixed donor B-A, within each genus, donor part, frame and name. Separate symmetric mean and antisymmetric half difference by receiver. Copying the other receiver is a retrospective diagnostic. Additive output bias cancels. Predict increment from E25 donor contrast with scalar, per-color slope or full ridge trained only on other-family card, pooled species and names within panel. Ridge .01 times mean diagonal. Post hoc compare to head patches using additional activations, not a cost-matched prediction. Secondary response of B34/9998. C for the species interaction across names, and cross precision stability. 21 stable subset descriptive.',
        rule='Use energy share and family resamples as before. Predominantly shared if share>.75 and lower>.5 in all 16. A real receiver contrast must replicate across precisions, C>.5 and lower>0 in all 8 and across names C>.3 lower>0 across all 16 for alias generality. Replay this contrast R>.5 signed lower>.5 gain>=.10 lower>0 against complement/turn every panel. Fixed-output models R>.5 signed lower>.5 vs zero every panel. Do not interpret differences with low precision agreement as stable.')
def dot12(t,u):return (t*u).reshape(85,-1).sum(1)
def concord(q,t,u):
    return ratio(2*dot12(t,u),norm(t)+norm(u),fam(q))
def predict12(q,x,y,b0):
    n=x.shape[-1];result={k:np.zeros_like(y) for k in ['scalar','diagonal','matrix']}
    f=fam(q)
    for h in np.unique(f):
        a=x[f!=h].reshape(-1,n);v=y[f!=h].reshape(-1,n)
        g=a.T@a;z=a.T@v;reg=.01*np.trace(g)/n
        W={'scalar':np.eye(n)*(np.trace(z)/np.trace(g)),'diagonal':np.diag(np.diag(z)/(np.diag(g)+reg)),
           'matrix':np.linalg.solve(g+reg*np.eye(n),z)}
        for k in result:
            r=b0[f==h]@W[k]
            result[k][f==h]=r-r.mean(-1,keepdims=True)
    return result
def specific(q,log):
    checkjoint(q);draw=draw12(q)
    report={};cases=[];rows=[];train={};cross={};ok=jt.rowsets(q)
    for j0,(key,j,a,space,whole,w) in enumerate(panels(JD)):
        if space not in ['ten','unit9998']:continue
        mode,fr,don,ord0,_=key.split('_')
        def absolute(z):
            val=z.reshape(85,2,2,-1).copy()
            val[:,1]*=-1
            return val
        def gap(t):return t[:,1]-t[:,0]
        P={k:absolute(w[:,:,i]-w[:,:,1]) for i,k in enumerate(CONDITIONS)}
        t=P['E27'];u=gap(t);reg=report[key]={}
        common=t.mean(1,keepdims=True)
        den=norm(t);mass=2*norm(common);dif=.5*norm(u)
        eq(mass+dif,den)
        share=ratio(mass,den,fam(q));alias=concord(q,u[:,0],u[:,1])
        reg.update(share=share,alias=alias,copy=float(score0(t,t[:,::-1])),known=float(mass[ok].sum()/den[ok].sum()))
        if mode=='native':cross[key]=u
        else:reg['precision']=concord(q,cross[key.replace('tail32','native')],u)
        def record(x,k,p,c):
            v=trial12(draw,x,p,c);reg[k]=v;rows.append(simple12(key,2526,k,v))
        for k,c in [('out5','out5_rest'),('PKV','PKV_rest'),('card','turnC'),('raw5','raw5_rest')]:
            record(u,'gap_'+k,gap(P[k]),gap(P[c]))
            record(common,'shared_'+k,P[k].mean(1,keepdims=True),P[c].mean(1,keepdims=True))
        if space=='ten':
            h=mode+don+ord0;x=absolute(w[:,:,1])
            if j==0:train[h]=(x,t)
            for k,v in predict12(q,*train[h],x).items():record(t,k,v,np.zeros_like(t))
            for i in range(85):
                cases.append(dict(case=key+'_'+str(i),family=fam(q)[i],den=den[i],shared=mass[i],difference=dif[i],
                    gap_cross=float(u[i,0]@u[i,1]),stable=bool(ok[i])))
        if j0%8==7:log(key,j0+1,64)
    return dict(panels=report),cases,rows
if __name__=='__main__':stage12(ID12,specific,specid())
