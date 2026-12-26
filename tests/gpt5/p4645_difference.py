from p4645_score import *
def compare(tag):
    check_write(Y,1<<23)
    p=verified45(tag[0]+'map1')
    ix=np.load(p/'index.npz');te=ix['test'];a=np.load(Y/(tag+'_items.npz'))
    pred=np.load(p/'predictions.npz');f=a['group'];y=a['margin'];rev=np.arange(len(f))^1
    delta=y[rev,0]-y[:,0]
    base=y[:,0];d=y-base[:,None]
    u=base.argmax(1);end=y[:,7].argmax(1)
    seen=(u!=end)
    def action(z):
        m=(z-z[rev])*.5;c=(z+z[rev])*.5
        return dict(odd=ratio(f,sq(m),sq(z)),scale=ratio(f,dot(delta,m),sq(delta)),full=ratio(f,sq(z),sq(delta)),direction=ci34(f,cos(m,delta)))
    def outcome(b,v):
        h=(b+v).argmax(1);g=b.argmax(1)
        return dict(start=int((g==u).sum()),initial3=int((np.argsort(-b,1)[:,:3]==np.argsort(-base,1)[:,2,None]).any(1).sum()),hits=int((seen&(h==end)&(g==u)).sum()),fp=int((~seen&(h!=g)).sum()),rms=np.sqrt(cluster(f,sq(b-base)).mean()/5).item())
    out=dict(branch={k:action(d[:,j])for j,k in enumerate(['','K','V','KV','Q','KQ','VQ','KVQ'])if j})
    ref=pred['h14'][te];d0=ref[:,0];alpha=.333 if tag=='qwen' else .436
    small=(d0+d0[rev])*.5+alpha*(d0-d0[rev])*.5
    single=d[:,1]+d[:,2]+d[:,4]
    out.update(scaled=outcome(small,ref[:,7]),sum=outcome(base,single),singleV=outcome(base,d[:,2]),knownKVQ=outcome(d0,d[:,7]))
    out['byArm']={}
    for key,v in dict(KV=d[:,3],Q=d[:,4],V=d[:,2],K=d[:,1],single=single,plus=d[:,3]+d[:,4]).items():
        out['byArm'][key]=dict(errorReduction=ratio(f,sq(d[:,7])-sq(d[:,7]-v),sq(d[:,7])),**outcome(base,v))
    # exact Shapley of output shift projected on natural species difference (not a partition of explained variance)
    ph=[]
    for bit in [1,2,4]:
        z=sum((1/6 if m.bit_count()==1 else 1/3)*(y[:,m|bit]-y[:,m]) for m in range(8)if not (m&bit))
        ph.append(z)
    assert abs(sum(ph)-d[:,7]).max()<1.e-8
    out['projected']={n:ratio(f,dot(q,delta),sq(delta))for n,q in zip('KVQ',ph)}
    ma=centre(np.load(p/'mirror.npy').astype(float))
    jj=np.searchsorted(te,ix['mirror']);g=f[jj];q=ma[:,0]
    out['mirror']={}
    for yy,key in [(ma,'C'),(y[jj][:,[0,3,4,7]],'D')]:
        a0=yy[:,0];dx=yy[:,3]-a0;truth=a0[np.arange(len(jj))^1]-a0
        out['mirror'][key]=dict(gain=ratio(g,sq(truth)-sq(truth-dx),sq(truth)),rms=float(np.sqrt(cluster(g,sq(dx)).mean()/5)))
    # Same direction scale and linear parity under output y. No refit.
    merged={}
    for k in ['h0','h8','h14','joint','char']:
        v=pred[k][te];h=v[:,7];dv=(h-h[rev])/2
        truth=(d[:,7]-d[rev,7])/2
        merged[k]=dict(odd=ratio(f,sq(truth)-sq(truth-dv),sq(truth)),even=ratio(f,sq(d[:,7]-truth)-sq(d[:,7]-truth-(h-dv)),sq(d[:,7]-truth)))
    out['contrast']=merged
    write(Y/(tag+'_difference.json'),out);print(out['projected'],out['sum'])
if __name__=='__main__':compare(sys.argv[1])
