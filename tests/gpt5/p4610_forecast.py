"""Forecast frozen on older 24 families. No receiver measurements past hs8."""
from p4610_base import *
import csv
def predict(d,out):
    train=read(R/'qwen.json')['rows'];test=read(d/'inputs.json')['rows'][-128:]
    bank=O/'assoc2/local'
    for n in ['x0.npy','x8.npy']:
        assert sha(bank/n)==read(O/'final.json')['files']['tests/gpt5/result/p4604/assoc2/local/'+n]
    prev=[np.load(bank/'x0.npy')[-512:],np.load(bank/'x8.npy')[-512:,0]]
    z=np.load(d/'early.npz')
    y=[];points=[];cases=[]
    def info(r):return set(r['ids'][r['start']:r['end']])
    src=R/'qwen-effects.csv'
    for w in csv.DictReader(src.open(encoding='utf-8-sig')):
        i,k,role,j=[int(w[q])for q in ['pair','side','role','slot']]
        idx=16*i+6*k
        rec=16*i+([[4,13],[10,15]][k][j] if role==0 else [[10,15],[4,13]][k][j] if role==1 else [[6,7,14],[0,1,12]][k][j])
        a=train[idx];b=train[rec]if i<24 else test[rec-384]
        assert (a['id']==b['id'])==(role==0) and b['form']==int(role!=2)
        row=list(np.eye(3)[role])
        row+=[len(a['ids']),len(b['ids']),a['end']-a['start'],b['end']-b['start'],len(b['ids'])-b['end'],len(info(a)&info(b))/len(info(a)|info(b)),int(a['ids'][a['end']-1]==b['ids'][b['end']-1])]
        for l,name in enumerate(('x0','x8')):
            u=prev[l][idx].astype(float)
            v=(prev[l][rec] if i<24 else z[name][rec-384]).astype(float)
            nu=np.linalg.norm(u,axis=1);nv=np.linalg.norm(v,axis=1)
            row+=list((u*v).sum(1)/nu/nv)+list(nu)+list(nv)
        points.append(row)
        if i<24:y.append([float(w[q])for q in ['D','forecast','actual']])
        else:cases.append([i-24,k,rec-384,role,j])
    tr=len(y);x=np.array(points);y=np.array(y);assert tr==336 and len(cases)==112
    # Categorical role intercept as training reference, continuous data standardized on training only.
    ref=x[:tr,:3];mu=(ref.T@y)/ref.sum(0)[:,None]
    estimates=[x[tr:,:3]@mu]
    muX=x[:tr].mean(0);sd=x[:tr].std(0)
    a=(x-muX)/np.where(sd>1e-6,sd,1.)
    a[:,sd<=1e-6]=0
    a=np.clip(a,-4,4)
    params=dict(role=mu,X=x,mean=muX,sd=sd,training=y)
    for size in (10,19,28):
        v=a[:,:size];p=v[:tr]
        coef=np.linalg.solve(p.T@p+10*np.eye(size),p.T@(y-y.mean(0)))
        params[str(size)]=coef
        estimates.append(y.mean(0)+v[tr:]@coef)
    np.savez(out/'prediction.npz',pred=estimates,cases=cases,**params)
    write(out/'freeze.json',dict(time=time.strftime('%F %T'),model='Qwen3-14B',code=sha(Path(__file__)),train=sha(src),lead=sha(d/'done.json'),pred=sha(out/'prediction.npz'),protocol=sha(B/'intervention.md')))
if __name__=='__main__':
    check_write(B,2**24)
    d=verify(sys.argv[1]);out=B/sys.argv[2];out.mkdir();predict(d,out)
