"""Single edge scores trained only on P4526 development families. No outcomes used for identity."""
import p4524_base
from p4527_capture import *
SITES27=[('name12',12,0),('name38',38,0),('answer7',7,3),('answer34',34,3),('boundary34',34,2)]
LEX27=['chars','unigram','quad','tokens','end','letters','tokensLength','suffix']
TAGS27=[*LEX27,*[s[0]for s in SITES27]]
def bundle27(label):
    if label=='fresh':
        r=members27();d=D27;idx=np.arange(len(r))
    else:
        tmp=np.load(P26/'local/panel.npz');idx=tmp['train' if label=='train' else 'test'];d=D25
        base=members25();r=[base[j] for j in idx]
    seq=seqs27(r)
    pairs,masks,margin=mask27(r,seq,prev27())
    return dict(a=r,seq=seq,pairs=pairs,masks=masks,margin=margin,d=d,idx=idx,
          y=np.array([inv.HUES.index(v['color'])for v in r]))
def state27(m,l,p):
    H=np.load(m['d']/f'hs{l}.npy',mmap_mode='r')
    return B17(H.reshape(-1,2,2,4,5120)[m['idx'],:,:,p]).astype(float)
def lex27(m,a):
    names=[v[('taxon','alias')[a]].lower() for v in m['a']]
    tokens=[t[a]for t in m['seq']]
    return dict(chars=[grams24(t)for t in names],unigram=[set(t)for t in names],
          quad=[{('..'+t+'..')[i:i+4] for i in range(len(t)+1)}for t in names],
          tokens=tokens,end=[(t[-1],)for t in tokens],letters=np.array([len(t)for t in names]),
          tokensLength=np.array([len(t)for t in tokens]),suffix=[(t[-3:],)for t in names])
def kernel27(x,y):
    if isinstance(x,np.ndarray):
        return np.minimum(x[:,None],y[None,:])/np.maximum(x[:,None],y[None,:])
    return binary24(x,y)
def matrices27(m):
    A,B=lex27(m,0),lex27(m,1)
    for k in LEX27:
        X=kernel27(A[k],B[k]);yield k,np.stack([X,X])
    for tag,l,pos in SITES27:
        H=unit23(state27(m,l,pos))
        yield tag,np.stack([H[:,0,o]@H[:,1,1-o].T for o in (0,1)])
def edges27(m):
    p=m['pairs'];i,j=p.T
    out=[]
    for tag,M in matrices27(m):
        out.append(np.stack([M[:,i,i],M[:,j,j],M[:,i,j],M[:,j,i]],-1).transpose(1,0,2))
    X=np.stack(out,-1)
    D=X[:,:,0]+X[:,:,1]-X[:,:,2]-X[:,:,3]
    need(np.max(abs(D[:,:,0]-m['margin'][:,None]))<1.e-12,'character definition')
    return X,D

METHODS27=['chars','lexical','hidden','combined','name38','answer34','boundary34','combinedShuffled']
def mechanism27(q,log):
    m=bundle27('train');X,D=edges27(m)
    log('development',1,3)
    keep=m['masks']['clean'];pairs=m['pairs'][keep];E=D[keep]
    groups=groups20(m,pairs)
    w=np.empty(len(E))
    for key,ix in groups:w[ix]=1/(len(groups)*len(ix)*2)
    W=np.repeat(w,2);Z=E.reshape(-1,len(TAGS27))
    norm=np.sqrt(W@(Z*Z));good=norm>1.e-10
    y=np.ones(len(W));coef=[];rows=[];summary=[]
    shuffled=np.repeat(np.random.default_rng(4527).choice([-1.,1.],len(w)),2)
    for key in METHODS27:
        b0=np.zeros(len(TAGS27))
        if key in TAGS27:b0[TAGS27.index(key)]=1.
        else:
            use=good.copy()
            if key=='lexical':use[len(LEX27):]=False
            if key=='hidden':use[:len(LEX27)]=False
            x=Z[:,use]/norm[use];labels=shuffled if key=='combinedShuffled'else y
            b0[use]=np.linalg.solve((x.T*W)@x+.1*np.eye(x.shape[1]),x.T@(W*labels))/norm[use]
        coef.append(b0)
        for tag,t,h in zip(TAGS27,b0,norm):rows.append(dict(model=key,feature=tag,raw=float(t),scaled=float(t*h),rms=float(h)))
        v=Z@b0
        summary.append(dict(model=key,rate=float(W@np.where(abs(v)<=1.e-7,.5,v>0)),maxAbs=float(abs(b0).max())))
    log('fixed coefficients',2,3)
    archive20(M27,coeff=np.stack(coef),development=E,weights=w,train=m['idx'],pairs=pairs)
    log('train only',3,3)
    return dict(features=TAGS27,methods=METHODS27,counts=count27(m['a'],pairs),
        limit='Only 155 old training species available, disjoint common pairs only. Normalized features with zero contrast are omitted. Development scores never evidence. Shared scalar edge score, no pair lookup in evaluation.'),rows,summary
if __name__=='__main__':
    stage27(M27,mechanism27,dict(capture=DESIGN27,formula='Unit raw states at indicated sites, equal genus, train on both opposite orders. Lexical lengths min/max, character unigram sets, bigram+trigram, boundary padded quadgrams. Ridge .1 on RMS-scaled features with no intercept (antisymmetric comparison). Single frozen random sign vector by pair for control.'),[N27],['p4527_capture.py'])
