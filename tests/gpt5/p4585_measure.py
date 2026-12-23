"""Local influence, calibration on unseen questions and protection. Unit of resampling is family."""
from p4585_step import *
import csv
ROLES=['train','rewrite','leaf','alias','aliasRewrite','aliasLeaf','near','nearRewrite','nearLeaf','wrong','wrongRewrite','wrongLeaf']
def relative(z):
    # target (scientific) as position 0, neighbor as position 6
    return np.stack([z[:,0],np.roll(z[:,1],-6,axis=1)],axis=1)
def interval(x,fam):
    x=np.asarray(x,float);m,inv=np.unique(fam,return_inverse=True);g=len(m)
    vec=np.bincount(inv,weights=x);n=np.bincount(inv)
    mult=np.random.default_rng(4585).multinomial(g,np.full(g,1/g),5000)
    return dict(value=float(x.mean()),ci=np.quantile((mult@vec)/(mult@n),[.025,.975]).tolist())
def inspect_grad():
    mat=jsonread(MAT);fam=[z[0]['family']for z in mat['examples']]
    checkgrad();ker=np.load(GR/'kernel.npz')
    s=np.load(GR/'scores.npy').reshape(-1,2,6,11)
    report=dict(count=len(s),white=(s.argmax(-1)==9).sum((0,1)).tolist(),blue=(s.argmax(-1)==1).sum((0,1)).tolist())
    ref=np.load(CA/'score.npy')[:,9].reshape(-1,2,2,2,11)[mat['oldIndex'],:,:,0].reshape(-1,2,2,11)
    now=s[:,:,[0,3]]
    report.update(shift=float(abs(center(now)-center(ref)).mean()),agreement=float((now.argmax(-1)==ref.argmax(-1)).mean()))
    print(report)
    out={};a=[]
    for name in ker.files:
        z=ker[name];k=z if name=='restricted'else z[:,::6]
        den=k[:,[0,1],[0,6]]
        gain=relative(k/den[:,:,None])
        avg=gain.mean(1)
        row={r:avg[:,i].mean().item()for i,r in enumerate(ROLES)}
        row['aliasGap']=interval(avg[:,3]-avg[:,9],fam)
        row['rewriteGap']=interval(avg[:,1]-avg[:,7],fam)
        row['gradientMedian']=float(np.median(np.sqrt(den)))
        if name!='restricted':
            cos=relative(k/np.sqrt(den[:,:,None]*np.diagonal(z,axis1=1,axis2=2)[:,None,:]).clip(min=1e-20))
            row['cosine']=cos.mean((0,1)).tolist()
        out[name]=row
        a.append([name,*[row[r]for r in ROLES],row['aliasGap']['value'],*row['aliasGap']['ci'],row['gradientMedian']])
        if name in ('restricted','embedding','B0O','B0V','B0D','B4D','B8D','B13D','B19D','B26D','B34D'):print(name,np.round([row[i]for i in ['rewrite','alias','near','wrong','leaf']],5),row['aliasGap'])
    with (R85/'kernel.csv').open('w',encoding='utf-8',newline='')as f:
        w=csv.writer(f);w.writerow(['module',*ROLES,'aliasGap','ciLow','ciHigh','gradientMedian']);w.writerows(a)
    save(R85/'reuse.json',dict(calibration=report,modules=out,role=ROLES))
def baseline():
    m=jsonread(MAT);sel=m['selected'];a=np.zeros((len(sel),2,12,2))
    def seq(r):return r['ids'][r['start']:r['end']]
    for j,i in enumerate(sel):
        rows=m['rows'][i*12:(i+1)*12]
        for c in [0,1]:
            x=seq(rows[c*6])
            for k,r in enumerate(rows):
                y=seq(r)
                a[j,c,k]=[.5*len(set(x)&set(y))/len(set(x)|set(y)),.5*(x[-1]==y[-1])]
    return a
def sse_compare(x,y,alt):
    sel=np.arange(12)>0
    a=y[:,:,sel];z=x[:,:,sel]
    def err(u):return float(np.sum((a-u)**2))
    return dict(R=1-err(z)/err(0),corr=float(np.corrcoef(a.flatten(),z.flatten())[0,1]),
          mae=float(np.mean(abs(a-z))),uniformR=1-err(.5)/err(0),
          jaccardR=1-err(alt[...,0][:,:,sel])/err(0),lastR=1-err(alt[...,1][:,:,sel])/err(0))
def steps(tag):
    d=verify85(tag)
    scores=np.load(d/'scores.npz');fc=np.load(GR/'forecast.npz')
    alt=relative(baseline());stats={}
    for arm in ARMS:
        y=margin(scores[arm]);base=margin(scores['base'])
        plus=relative(y[:,:,0]-base[:,None,:]);minus=relative(y[:,:,1]-base[:,None,:])
        central=(plus-minus)/2;pred=relative(fc[arm])
        v={lab:sse_compare(pred,act,alt)for lab,act in [('central',central),('positive',plus),('negative',-minus)]}
        v['doseNormMedian']=float(np.median(np.sqrt(.5*fc[arm+'_scale'])))
        v['pass']=bool(v['central']['R']>=.8 and all(v['central']['R']>v['central'][c]for c in ['uniformR','lastR','jaccardR']))
        v['measures']={key:arr.mean((0,1)).tolist()for key,arr in [('pred',pred),('centralMean',central),('actual',plus),('curvature',abs(plus+minus)/2)]}
        v['aliasGap']=interval((plus[:,:,3]-plus[:,:,9]).mean(1),np.arange(len(y)))
        v['rmse']=((central-pred)**2).mean((0,1))**.5
        v['rmse']=v['rmse'].tolist()
        v['gapR']=float(1-(((central[:,:,3]-central[:,:,9])-(pred[:,:,3]-pred[:,:,9]))**2).sum()/((central[:,:,3]-central[:,:,9])**2).sum()) if arm!='restricted' else None
        stats[arm]=v
        print(arm,v['central'],v['positive']['R'],v['gapR'],np.round(v['measures']['actual'],4))
    save(R85/'single.json',stats)
if __name__=='__main__':
    if sys.argv[-1]=='grad':inspect_grad()
    else:steps(sys.argv[-1])
