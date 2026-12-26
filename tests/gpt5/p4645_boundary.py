"""Threshold diagnostic QKV swap vs no-op reference. True initial and treatment quantities used only in stated oracle cuts."""
from p4645_score import *
def boundary(tag):
    check_write(Y,1<<24)
    p=verified45(tag[0]+'map1')
    a=np.load(Y/(tag+'_items.npz'));f=a['group'];b=a['margin'][:,0];y=a['margin'][:,7]
    n=len(f);ii=np.arange(n);order=np.argsort(-b,1)
    w=order[:,0];m=b[ii,w]-b[ii,order[:,1]]
    end=y.argmax(1);flip=w!=end
    r=np.load(p/'index.npz')
    pred=np.load(p/'predictions.npz');te=r['test']
    by={}
    for key in ['char','h0','h8','h14','joint']:
        c=pred[key][te];v=c[:,0];d=c[:,7]
        def stats(p1,p2):
            initial=p1.argmax(1);final=p2.argmax(1)
            flag=initial!=final
            return dict(hit=int(sum((initial==w)&(final==end)&flip)),fp=int(sum(flag&~flip)),signals=int(sum(flag)))
        vv=np.sort(v,axis=1);margin=vv[:,-1]-vv[:,-2]
        by[key]=dict(full=stats(v,v+d),knownStart=stats(b,b+d),knownEffect=stats(v,v+y-b),marginMAE=ci34(f,abs(margin-m)),
         nearPrecision=int(sum((margin<=.25)&(m<=.25))),nearN=int(sum(margin<=.25)))
    out=dict(predictions=by,flips=int(flip.sum()),nearN=int(sum(m<=.25)),nearFlip=int(sum((m<=.25)&flip)),
      offTop2=int(sum((end!=order[:,1])&flip)),maxAbsError=float(abs((b-y).sum(1)).max()))
    rank=np.argmax(order==end[:,None],1)
    out['rankCount']=np.bincount(rank,minlength=11).tolist()
    # scale-free necessary and sufficient crossing statistic for fixed winner and all ten rivals
    margin=b[ii,w][:,None]-b
    delta=(y-b)-(y-b)[ii,w][:,None]
    precision=margin-delta
    precision[ii,w]=np.inf
    crossed=precision.min(1)<0
    assert np.all(crossed==flip)
    out['eligibleFlip']=int(sum(a['ok']&~a['same']&flip))
    out['example']=[dict(index=j,margin=m[j],rival=int(order[j,1]),old=int(w[j]),end=int(end[j]),remaining=precision[j].min())for j in [127,620]]
    write(Y/(tag+'_boundary.json'),out)
    print(tag,out['rankCount'],out['predictions']['h14'])
if __name__=='__main__':boundary(sys.argv[1])
