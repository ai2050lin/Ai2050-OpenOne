"""Exploratory P4721 double-name check. Same-flower, wordpiece-disjoint pairs."""
from p4722_score import *
from p4722_predict import unit,form,kernel
def audit_names(tag):
    folder=R/tag
    doc=read(R/(tag+'.json'));v=np.load(folder/'test.npz')
    flags=np.load(folder/'behavior.npz')['flags']
    ts=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    def ids(i,form):
        words=[x[form] for x in pairs[i]['pair']]
        return set.union(*[set(ts.encode(w,add_special_tokens=False).ids)for w in words])
    clean=np.array([dual[i] and not ids(i,'n')&ids(i,'alias')for i in range(len(pairs))])
    ix=validset&dual&(flags[:,0]==1)&clean
    train=dev&dual
    X,L=form(tag)
    rng=np.random.default_rng(4722)
    W=rng.multinomial(count(ix),np.ones(count(ix))/count(ix),size=5000)/count(ix)
    def stat(d):
        return [float(d.mean()),*np.quantile(W@d,[.025,.975]).tolist()]
    a={}
    for path in sorted(folder.glob('h*.npz')):
        k=int(path.stem[1:])
        if not k:continue
        u=np.load(path);left=diff(u['last']).astype(float);right=diff(u['alias']).astype(float)
        assert np.allclose(left[~dual],right[~dual])
        def compare(l,r):
            # map training pair contrast to the other system of names; no held-out label
            a=unit(l).reshape(len(l),-1)*.5
            b=unit(r).reshape(len(r),-1)*.5
            g=a[train]@a[train].T
            H=(a[ix]@a[train].T)@np.linalg.solve(g+.5*np.eye(len(g)),b[train])
            return stat(1-np.square(H-b[ix]).sum(1))
        l,r=unit(left[ix]),unit(right[ix])
        a[str(k)]=dict(cosine=stat((l*r).sum(-1).mean(-1)),
            by_question=[stat(d)for d in (l*r).sum(-1).T],forward=compare(left,right),reverse=compare(right,left))
    k=round(describe(tag)['blocks']*.85)
    S=np.load(folder/f'square{k}.npy')
    note=dict(train=count(train),n=count(ix),genera=[pairs[i]['g']for i in np.where(ix)[0]],states=a,
              alias_mse_advantage=stat((S[4,ix]-S[3,ix]).mean((1,2))))
    print(tag,count(ix),count(train),np.round(a[str(k)]['cosine'],5),np.round(a[str(k)]['forward'],5),np.round(note['alias_mse_advantage'],6))
    write(folder/'alias.json',note)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:audit_names(tag)
