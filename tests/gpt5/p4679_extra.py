"""Additional estimands, kept separate from the protocol."""
from p4679_metrics import *

def diagnostics(tag):
    directory=B/tag[0]
    z,anon,a,p,tr,base,rows=data(tag)
    fit=p['joint20']
    coef=(tr[28,alt]-tr[28])
    estimated=fit[:,0]
    pred=fit[:,56:67]
    ref=z.argsort(1)
    u,v=ref[:,-1],ref[:,-2]
    # Signed prediction for the actual two competitors; indices used at evaluation only.
    err=(pred[ix,u]-pred[ix,v])-boundary(z)
    site=np.load(directory/'site.npz')
    trace={}
    results={}
    for kind,w in [('real',groups<24),('material',groups>=24)]:
        for f,lim in [('verb',ix%8<4),('ordinal',ix%8>=4),('all',ix>=0)]:
            key=kind+'_'+f
            m=w&lim
            e=m&diff
            contrast=lambda x: x*(2*inn-1)+(x*(2*inn-1))[alt]
            ev=lambda x:stat(x,m)
            row=dict(coef_mae=ev(abs(coef-estimated)),coef_zero_mae=ev(abs(coef)),
              coef_sign=ev(coef*estimated>0),truePairMAE=ev(abs(err)),
              truePairOrder=ev(pred[ix,u]>pred[ix,v]),
              bothTop=ev((pred.argmax(1)==u)&(pred.argsort(1)[:,-2]==v)),
              center=ev(boundary(z)),coefR=stat(coef**2-(coef-estimated)**2,m,coef**2),
              direction=ev((estimated>0)==(inn==0)))
            for k in (14,20,24,28):
                row['natural'+str(k)]=ev(contrast(tr[k]))
            for window,span in [('E',range(14,20)),('L',range(24,28))]:
                a0,m0=[],[]
                for k in span:
                    x,h,y=site[f'{k}_{window}111'].T
                    a0.append(contrast(h-x));m0.append(contrast(y-h))
                row[window+'att']=ev(sum(a0))
                row[window+'mlp']=ev(sum(m0))
                row[window+'lost']=ev(contrast(site[window+'dose']))
                row[window+'gate']=stat(margin(z)-margin(a[window+'gate']),e)
                row[window+'up']=stat(margin(z)-margin(a[window+'up']),e)
                row[window+'bypass']=stat(margin(a[window+'000']),e)
                terms={}
                def change(j):
                    x=site[f'{span.stop-1}_{window}{j:03b}'][:,2]
                    return contrast(x)
                for name,bit in [('P',4),('V',2),('M',1)]:
                    terms[name]=ev(sum((change(j+bit)-change(j))/(3*comb(2,j.bit_count())) for j in range(8) if not j&bit))
                row[window+'shap']=terms
            if kind=='material':
                reverse={}
                for label,op in dict(natural=z,anonymous=anon,**{k:a[k] for k in ('E000','Esave','L000','Lsave','both')}).items():
                    t=(op.argmax(-1)==truth)[e].reshape(12,2,-1)
                    reverse[label]=[int(t[:,0].sum()),int(t[:,1].sum()),int(t.all(1).sum()),int(t.all((1,2)).sum())]
                row['reverse']=reverse
            results[key]=row
    write(B/f'{tag}_extra.json',results)

if __name__=='__main__':
    for tag in sys.argv[1:] or models:diagnostics(tag)
