from p4621_solve import *
from tokenizers import Tokenizer
def main():
    check_write(C,1<<25);assert not (C/'matched.json').exists()
    f=np.load(C/'edits.npz');w=f['weights'][0]
    caps=np.load(B/'solver.npz')['caps'];K=np.load(C/'kernel1/bank.npz')['K']
    extra=read(C/'constraints.json')
    output=w.copy();res=[]
    for z,r in np.ndindex(51,2):
        sl=np.arange(z*28,z*28+28)
        ix,sign,req,p=map(np.array,zip(*extra[2*z+r]['extra']))
        prior=w[z,r,sl];base=K[np.ix_(sl,sl)]
        A=np.linalg.pinv(base,rcond=1.e-6,hermitian=True)@K[np.ix_(sl,ix)]
        ids=np.r_[sl,ix];G=K[np.ix_(ids,ids)]
        P=np.vstack([-A,np.eye(len(ix))])
        gram=P.T@G@P
        e,v=np.linalg.eigh(gram);keep=e>max(1.e-6*e[-1],1.e-7)
        H=P@(v[:,keep]/np.sqrt(e[keep]))
        old=w[z,r,ids]
        norm=old@G@old
        room=caps[z,r]**2-norm
        if room>1.e-5:
            T=(G@H)[28:]*sign[:,None]
            gap=sign*(G@old)[28:]-req
            def loss(x):
                a=np.minimum(gap+T@x,0)
                return (4*a@a+.03*x@x)/100,(8*a@T+.06*x)/100
            h=old@G@H
            fit=minimize(loss,np.zeros(len(h)),jac=True,method='SLSQP',constraints=dict(type='ineq',fun=lambda x:room-x@x-2*h@x,jac=lambda x:-2*(h+x)),options=dict(maxiter=600,ftol=1e-10))
            assert fit.success,fit.message
            output[z,r,ids]=old+H@fit.x
        change=output[z,r,ids]-old
        res.append([float(abs(G[:28]@change).max()),float(np.linalg.norm(change)),float(output[z,r,ids]@G@output[z,r,ids]-caps[z,r]**2)])
    print('max errors',np.max(res,0),'changed',sum(k[1]>1e-5 for k in res))
    assert np.max(res,0)[-1]<.0002
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    rr=[]
    for item in read(B/'rows.json')[:612]:
        tail=['Which hue describes its flowers: "','Which hue describes its leaves: "','How are its leaves arranged:'][item['attr']]
        text=item['text'].rsplit('\n',1)[0]+'\n'+tail;tid=tok.encode(text).ids
        assert tid[:item['end']]==item['ids'][:item['end']]
        rr.append(dict(item,text=text,ids=tid,q=10))
    np.savez(C/'match.npz',W=np.stack([w,output]),res=res,query=f['queries'])
    write(C/'q10.json',rr)
    write(C/'matched.json',dict(time=time.strftime('%F %T'),files={str(p.relative_to(ROOT)):sha(p)for p in [C/'q10.json',C/'matched.md',C/'match.npz',Path(__file__)]}))
    print(max(len(r['ids'])for r in rr))
if __name__=='__main__':main()
