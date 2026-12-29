from p4705_score import *
def run(tag):
    root=R/tag[0]
    old.verify(R/'extra_lock.json')
    assert (root/'test.npz').stat().st_mtime_ns>(R/'extra_lock.json').stat().st_mtime_ns
    a=dict(np.load(root/'test.npz'))
    cal=np.load(prev02/tag[0]/'arms.npz')['cal'][96:].argmax(1).reshape(32,3)
    s=derivative(a,'S');u=derivative(a,'U');d=center(a['goal'])-center(a['base'])
    def cos(j):return total(dot(j,d))/np.sqrt(total(sq(j))*total(sq(d)))
    xx=a['trace'].astype(float)
    vcos=ci(total(xx[:,:,4].T)/np.sqrt(total((xx[:,:,0]**2).T)*total((xx[:,:,1]**2).T)))
    test=read(R/f'{tag}.json')
    i=np.arange(512);pick=np.array([r['chosen']for r in test['rows'][512:]])
    own=cal[i//16,2*(~pick)]
    good=(own==a['natural'].argmax(1))
    m=good&good[i^1]&(own!=own[i^1])
    seen=np.flatnonzero(m)
    qualified=dict(n=len(seen),groups=len(set((seen//16).tolist())),rows=seen.tolist(),
                   slope={k:mean((dot(w,d)>0)&m)[0]*512 for k,w in [('S',s),('U',u)]})
    ans=dict(alignment=ci(cos(s)-cos(u)),length=ci(np.sqrt(total(sq(s))/total(sq(u)))),
        vcos=vcos,qualified=qualified)
    tri=np.load(root/'three.npz')['natural'].argmax(1).reshape(32,4,3,3)
    valid=cal.min(1)!=cal.max(1)
    def select(z,j):
        hits=z==cal[:,j,None,None]
        return hits[:,:,j].astype(float)-.5*(hits[:,:,(j+1)%3].astype(float)+hits[:,:,(j+2)%3])
    for key,mode in zip(labels,range(4)):
        z=tri[:,mode]
        diffs=np.stack([select(z,j)for j in range(3)],2)
        def stat(x):return ratio(x*valid[:,None],np.broadcast_to(valid[:,None],x.shape))
        slots=[stat(diffs[:,:,j])for j in range(3)]
        words=[stat(diffs[:,np.arange(3),(j-np.arange(3))%3])for j in range(3)]
        ans[key]=dict(fixedSlot=slots,word=words)
    write(R/f'{tag}_detail.json',ans)
    print(tag,'cos gap, length ratio, input cosine',*[np.round(ans[k],4)for k in ['alignment','length','vcos']])
    print('form match',np.round(ans['meaning']['word'],3),'slots',np.round(ans['meaning']['fixedSlot'],3))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
