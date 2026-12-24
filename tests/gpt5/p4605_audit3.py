"""Reconstruct target and protection sets in absolute order. Check doses, margins and frozen SHA files."""
from p4605_learn import *
import csv
def verify(tag):
    d=ok5(tag);p=jsonread(d.parent/'offline_plan.json')['design']
    sd,ld=[U/k/'local'for k in p['tags']]
    for a,h in zip((sd,ld),p['refs']):check(a/'index.json',h)
    H=jsonread(ld/'history.json');K=np.load(ld/'stats.npz');summary=jsonread(U/'report.json')
    data=np.load(d/'scores.npz');check0=jsonread(d/'check.json')
    sel,pairs,z,ix,tr,far=ids5()
    rows=list(csv.DictReader((U/'edits.csv').open(encoding='utf8')))
    ref=np.load(G/'base.npy')[ix].reshape(32,16,11).argmax(-1)
    err=[];sums=[];margins=[];diag=[]
    state=['right0','wrong0','none0'];a=0
    def margin(y,hue):
        return y[:,hue]-np.log(np.exp(np.delete(y,hue,axis=1)).sum(1))
    for k,n in methods:
        lab=k+str(n)
        strict=np.zeros((32,2),bool)
        for j in [0,1]:
            key=name(k,n,j);r=H[key];T=np.arange(32)*6+j*3
            seq=0
            for it,w in enumerate(r):
                m=K[f"K{it}_{w['slot']}"]
                alpha=K[key+'_'+str(it)]
                assert not alpha[T+1].any()
                ds=float(np.sqrt(alpha@m@alpha))
                seq+=ds;err.extend([abs(ds/w['length']-1),abs(n*ds/w['budget']-1)])
            need(len(r)==n,'steps')
            err.extend([abs(seq/r[0]['budget']-1),abs(check0['norms'][a]/r[-1]['net']-1)])
            a+=1
            for i,plant in enumerate(pairs):
                rr=rows[len(sums)*64+i*2+j]
                assert rr['teach']==plant['ab'][j]['id'] and rr['method']==lab
                targ=[6*j+u for u in [0,1,3,4]]+[12+2*j,13+2*j]
                safe=list(set(range(16))-set(targ))
                y=data[key][i].astype(float);arg=y.argmax(-1)
                hit=int((arg[targ]==z[i]).sum());bad=int((arg[safe]!=ref[i,safe]).sum())
                strict[i,j]=hit==6 and bad==0
                assert [hit,bad,int(strict[i,j])]==[int(rr[v])for v in ['hit6','damage10','success']]
                b0=data[state[pos(k)]][i].astype(float)
                diff=margin(y,z[i])-margin(b0,z[i])
                for u,col in [(j,'own'),(1-j,'other')]:
                    margins.append(abs(diff[[6*u+4,13+2*u]].mean()-float(rr[col])))
        assert [strict.sum(),strict.all(1).sum()]==summary[lab]['all']['strict']
        sums.append(lab)
    # Baseline training rows newly recomputed by reload.
    for j,key in enumerate(state):
        diag.append(float(np.max(abs(K[f's0_{j}']-data[key][:32,tp].reshape(-1,11)))))
    par=np.load(sd/'params.npz')
    b0=np.load(O/'assoc2/local/assoc.npz')
    X=par['X'].astype(float);A=par['joint'].astype(float);V=par['V'].astype(float)
    base=b0['neutral'][:,:4,0].astype(float);need(np.max(abs(V-(base[:,0]-base[:,2])/2))<.0001,'value')
    goal=np.array([0.,1.,0.,-1.])[None,:,None]*V[:,None]
    cert=[]
    for j in [0,1]:
        calc=X[:,j]@A.T@V
        cert.append(float(((calc-goal)**2).sum((1,2))[sel].__truediv__((goal**2).sum((1,2))[sel]).mean()))
    known=jsonread(sd/'load.json')['101']['error']['joint']
    need(np.max(abs(np.array(cert)-known))<1e-5 and max(err)<.001 and max(margins)<1e-7 and max(diag)<.0005,'conformance')
    report=dict(share=cert,rows=len(rows),methods=sums,relativeBudgetError=float(max(err)),marginError=float(max(margins)),
        trainReplay=diag,full=check0['endpoint'],base=check0['base'],dense=check0['dense'])
    save(U/'audit.json',report);print(report)
def final():
    check(O/'final.json',REF)
    stages=['share1','train1','test1','learn1','replay3']
    for tag in stages:ok5(tag)
    for k,h in jsonread(U/'seal.json')['files'].items():check(U/k,h)
    paths=list(Path(__file__).parent.glob('p4605_*.py'))+[x for x in U.rglob('*')if x.is_file()and x!=U/'final.json']
    dig={x.relative_to(ROOT).as_posix():sha(x)for x in sorted(paths)}
    save(U/'final.json',dict(phase=4605,stages=stages,failed=['replay1','replay2'],source=REF,files=dig,offline=True))
    for k,h in jsonread(U/'final.json')['files'].items():check(ROOT/k,h)
    print(len(dig),sha(U/'final.json'))
if __name__=='__main__':
    if sys.argv[1]=='final':final()
    else:verify(sys.argv[1])
