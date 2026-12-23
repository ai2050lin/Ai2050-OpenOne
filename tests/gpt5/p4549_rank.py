from p4549_base import *
def signed(x):
    return (x[:,:,0,0]-x[:,:,0,1]-x[:,:,1,0]+x[:,:,1,1])/4
def uniform(rows):
    gen=[v['genus']for v in rows]
    _,inv,n=np.unique(gen,return_inverse=True,return_counts=True)
    return (1./n[inv])/len(n)
def pick(scores,mass,lo,hi):
    ranking=scores.min(0)
    candidates=ranking[lo:hi].max(-1)
    order=np.argsort(-candidates.ravel(),kind='stable')
    def decode(i):
        l,h=divmod(int(i),40);l+=lo
        return [l,h,int(np.argmax(ranking[l,h]))]
    chosen=[decode(i)for i in order[:8]]
    banned=set(tuple(p[:2])for p in chosen)
    ctl=[]
    for l,h,s in chosen:
        choice=min((abs(mass[l,k,s]-mass[l,h,s]),k)for k in range(40)if (l,k)not in banned)[1]
        banned.add((l,choice));ctl.append([l,choice,s])
    return chosen,ctl
def run(d,store):
    mat=cases()['dev'];n=len(mat['items']);w=uniform(mat['items'])
    vals=np.load(D/'discover/local/field.npz')['heads'].astype(float)
    require(vals.shape==(len(mat['rows']),40,40,3,2),'field')
    x=vals[:n*8].reshape(n,2,2,2,40,40,3,2)
    scores=np.einsum('p,prlhs->rlhs',w,signed(np.tanh(x[...,0]*.5)*x[...,1]))
    mass=np.einsum('p,prablhs->lhs',w,x[...,1])/8.
    names=['early','ctrl','late','lateCtrl']
    selected=dict(zip(names,(*pick(scores,mass,0,24),*pick(scores,mass,24,40))))
    tab=[]
    for label,chosen in selected.items():
        for j,(l,h,s) in enumerate(chosen):
            tab.append(dict(panel=label,rank=j,layer=l,head=h,site=s,dev0=scores[0,l,h,s],dev1=scores[1,l,h,s],mass=mass[l,h,s]))
    check41(d,'heads.csv',tab,store);pack(d,'dev.npz',dict(scores=scores,mass=mass),store)
    native=np.load(D/'discover/local/field.npz')['score'][:n*8,:11].reshape(n,2,2,2,11)
    colors=np.array([x['gold']for x in mat['items']])[:,None,None,:]
    wins=win(native.reshape(-1,2,11)).reshape(n,2,2,2)
    base=dict(pairs=n,correct=int((wins==colors).sum()),rows=n*8,complete=int((wins==colors).all((1,2,3)).sum()))
    out=dict(heads=selected,behavior=base)
    if store:save(d/'freeze.json',out)
    else:require(read(d/'freeze.json')==out,'freeze')
    print(out)
if __name__=='__main__':calc(protocol('freeze',SPEC49,['rank'],['roster','discover']),run)
