"""Post-run reconstruction: exclude diagonal from fitting. Diagonal is natural, no fitted self effect."""
from p4700_score import *
def matrix(tag):
    out=R/tag[0]
    a,b=[np.load(out/(k+'.npz'))for k in ['arms','blind']]
    nat=center(a['base']).reshape(n,8,4,11)
    real=np.empty((n,8,4,4,11));pred=np.empty_like(real)
    for i in range(4):
        for j in range(4):
            k=i^j
            real[:,:,i,j]=center(a[['base','dynamic','donor2','donor3'][k]]).reshape(n,8,4,11)[:,:,i]
            pred[:,:,i,j]=b['joint'+(str(k)if k else 'Base')].reshape(n,8,4,11)[:,:,i]
    row,col=np.where(~np.eye(4,dtype=bool))
    d=real[:,:,row,col]-nat[:,:,col]
    pm=pred[:,:,row,col]-b['jointBase'].reshape(n,8,4,11)[:,:,col]
    def decompose(delta):
        m,r,s=components(delta.reshape(-1,11))
        m,r,s=[v.reshape(n,8,4,11)for v in (m,r,s)]
        residual=delta-m[:,:,row]-r[:,:,row]-s[:,:,col]
        for i in range(4):
            assert abs(residual[:,:,row==i].sum(2)).max()<1e-7
            assert abs(residual[:,:,col==i].sum(2)).max()<1e-7
        # Missing diagonal makes r and s nonorthogonal. Keep their joint energy.
        return m,r,s,residual
    m,r,s,f=decompose(d)
    assert abs(decompose(pm)[-1]).max()<1e-7
    np.savez(R/f'{tag}_matrix.npz',observed=real,forecast=pred,receiver=row,donor=col,delta=d,
       predictedDelta=pm,level=m,receiverMain=r,donorMain=s,interaction=f)
    summary={}
    for key,frames in [('focal',[0,1,6,7]),('anchor',[2,3,4,5])]:
        select=lambda v:v[:,frames]
        truth=select(real[:,:,row,col])
        alt=truth-select(f)
        changes=truth.argmax(-1)!=alt.argmax(-1)
        y=select(nat[:,:,col])
        x=select(nat[:,:,row])
        weak=(np.sort(y,axis=-1)[...,-1]-np.sort(y,axis=-1)[...,-2])<=1
        third=(truth.argmax(-1)!=x.argmax(-1))&(truth.argmax(-1)!=y.argmax(-1))&(x.argmax(-1)!=y.argmax(-1))
        energy=lambda v:accum(sq(select(v)))
        def frac(v):return ci(energy(v)/energy(d))
        energyTotal=energy(d)
        assert np.allclose(energyTotal,energy(m[:,:,row])+energy(r[:,:,row]+s[:,:,col])+energy(f))
        # Oracle substitutions isolate the current error budget. They are not blind.
        yhat=select(b['jointBase'].reshape(n,8,4,11)[:,:,col])
        errors={}
        for lab,value in [('forecast',yhat+select(pm)),('trueDonor',y+select(pm)),('trueCorrection',yhat+select(d))]:
            correct=value.argmax(-1)==truth.argmax(-1)
            errors[lab]=[int(correct.sum()),int((correct&third&weak).sum())]
        summary[key]=dict(level=frac(m[:,:,row]),add=frac(r[:,:,row]+s[:,:,col]),I=frac(f),
             removeChange=int(changes.sum()),removeThird=int((changes&third&weak).sum()),total=changes.size,weakThird=int((third&weak).sum()),oracle=errors)
    write(R/f'{tag}_matrix.json',summary)
    print(tag,summary['focal'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:matrix(tag)
