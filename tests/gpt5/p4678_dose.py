"""Post hoc sign-only policy, exact lookup in the two precomputed fixed-dose arms."""
from p4678_metrics import *


def run(tag):
    d=B/tag[0]
    z=grid(np.load(d/'scores.npy'))
    a={k:grid(v) for k,v in np.load(d/'arms.npz').items()}
    p=np.load(d/'pred.npz')
    truth=np.load(d/'last.npy',mmap_mode='r')[28,:1280]
    v=np.load(U/(tag[0]+'t')/'operations.npz')['direct']
    h=grid(truth@v)/(v@v)
    alpha=h[:,swap]-h
    selected=((z.argmax(2)==gold)[:,S].all(1)&valid)
    out={}
    for k in ['joint0','joint4','joint8','bag14','joint14']:
        b=grid(p[k])[:,:,0]
        yy=np.where((b>=0)[:,:,None],a['111'],a['minus'])
        ok=(yy.argmax(2)==gold[:,swap])[:,S]
        init=(z.argmax(2)==gold)[:,S]
        learnt=((a['predict'].argmax(2)==gold[:,swap]))[:,S]
        delta=col((yy-z)[:,S])
        target=col((z[:,swap]-z)[:,S])
        out[k]=dict(hits=int(ok[valid].sum()),same_hurt=int((~ok&init)[~valid].sum()),
            same_gain=int((ok&~init)[~valid].sum()),known_hits=int(ok[selected].sum()),
            known_four=int(ok[selected].all(1).sum()),R=r2(delta,target),ind=r2(indiv(delta),indiv(target)),
            vs_learned=stat(ok.astype(float)-learnt,valid),
            error=stat(abs(alpha[:,S]-b[:,S])),absdose=stat(abs(b[:,S])),
            actual=stat(abs(alpha[:,S])),sign=int((b[:,S]*np.array([1,-1,1,-1])>0).sum()),
            sign_by=(b[:,S]*np.array([1,-1,1,-1])>0).sum(0).tolist(),
            gap=stat(abs(alpha[:,S])-abs(b[:,S])))
    write(B/(tag+'_dose.json'),out)
    print(tag,out['joint14'])


if __name__=='__main__':
    for tag in sys.argv[1:] or models:
        run(tag)
