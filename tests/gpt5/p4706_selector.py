"""Post-main diagnostic. Train targets only come from the old training split."""
from p4706_score import *
def signs(rows):
    return np.array([1. if r['ids'][min(r['lo'],r['reflo'])-4]==r['ids'][-11] else -1. for r in rows])
def pair(x):
    delta=x[::2,::2]+x[1::2,1::2]-x[::2,1::2]-x[1::2,::2]
    return np.kron(delta,[[1.,-1.],[-1.,1.]])
def scale(m):return m/max(1e-5,np.trace(m[:,:512])/512)
def sign_accuracy(y,targ):
    return ci(total(.5+.5*y*targ)/len(y))
def run(tag):
    doc=read(R/f'{tag}.json');root=R/tag[0]
    olddoc=read(prev04/f'{tag}.json')
    trainrows=doc['train'];new=doc['rows']
    ref=olddoc['rows'][1024:]
    ids=np.array([x['index']for x in trainrows])
    trainSign=signs(trainrows)
    assert np.array_equal(trainSign[::2],-trainSign[1::2])
    def order(rows):return np.array([1 if v['lo']<v['reflo']else -1 for v in rows])
    trainObject=trainSign*order(trainrows)
    oldSame=np.array([r['frame']in frames for r in ref])
    assert oldSame.sum()==512
    assert np.array_equal(signs(ref)[np.arange(1024)^2],-signs(ref))
    trainY=response(np.load(prev05/tag[0]/'train.npz'))[:,:11]
    truth=deriv(np.load(root/'test.npz'),'S')
    den=total(sq(truth-trainY.mean(0)))
    stats={};save={}
    for k in [0,8,14]:
        gram=np.load(root/f'g{k}.npy').astype(float)
        m=gram[5:11].mean(0)
        coef=scale(pair(m))
        alpha=np.linalg.solve(coef[:,:512]+.05*np.eye(512),trainSign)
        guess=np.sign(coef[:,512:].T@alpha)
        g0=np.load(prev04/tag[0]/f'gram{k}.npy',mmap_mode='r')
        cross=sum(v[np.ix_(ids,np.arange(1024,2048))].astype(float)for v in g0[5:11])/6
        predOld=np.sign(pair(cross).T@alpha)
        assert np.array_equal(guess[::2],-guess[1::2])
        # Commit all generated signs to RAM before scoring.
        save['new'+str(k)]=guess;save['old'+str(k)]=predOld
        mName=scale(gram[:4].mean(0))+scale(gram[11:].mean(0))
        candidates=dict(learned=guess*order(new),exact=signs(new)*order(new),constant=np.ones(512))
        vals={}
        for key,sg in candidates.items():
            orient=np.ones(512)if key=='constant'else trainObject
            g=mName*np.outer(orient,np.r_[orient,sg])
            p=solve(g,trainY);save[key+str(k)]=p
            vals[key]=1-total(sq(p-truth))/den
        stats[str(k)]=out=dict(think=sign_accuracy(guess[np.arange(512)%4<2],signs(new)[np.arange(512)%4<2]),
             point=sign_accuracy(guess[np.arange(512)%4>=2],signs(new)[np.arange(512)%4>=2]),
             same=sign_accuracy(predOld[oldSame],signs(ref)[oldSame]),
             opposite=sign_accuracy(predOld[~oldSame],signs(ref)[~oldSame]),
             both=ci(total(((predOld*signs(ref)>0)&((predOld*signs(ref))[np.arange(1024)^2]>0)).astype(float))/1024),
             delta=ci(vals['learned']-vals['constant']),**{j:ci(v) for j,v in vals.items()})
        out['pass']=bool(min(out[j][1]for j in ('think','point','opposite'))>.5 and out['delta'][1]>0)
        print(tag,k,{j:round(v[0],4)if isinstance(v,list)else v for j,v in out.items()})
    write(R/f'{tag}_selector.json',stats)
    np.savez(R/f'{tag}_selector.npz',**save)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
