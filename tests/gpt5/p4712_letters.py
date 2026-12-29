"""Exploratory diagnostic: do aligned changes track role or literal A/B letter?"""
from p4712_score import *
def diag(tag):
    f=R/tag[0];y=np.load(f/'test.npz');p=np.load(f/'sealed.npz')
    rows=read(R/(tag+'.json'))['rows'][FIT:]
    # Units: two replicas times two letter settings. Last four per replica lack matching letter.
    ids=np.arange(40).reshape(2,20)[:,:16].reshape(2,2,2,4).transpose(1,3,0,2).reshape(8,2,2)
    for block0 in ids:
        for j in range(32):
            cols=[rows[i*32+j]for i in block0.ravel()]
            assert len(set(r['ids'][-11]for r in cols))==1
            assert [r['group'] for r in cols]==['A','B']*2
    result={}
    for key in ['K','S','P','W','signed','route','B']:
        x=y[key].astype(float)
        if key in ['route','B']:
            x=cen(x)
        else:x=x[:,1:]
        z=x.reshape(40,2,2,8,-1)
        # Same group contrast orientation in both templates. For K/S use the change at inactive receiver.
        if key in ['route','B']:z=z[:,:,1]-z[:,:,0]
        else:z=z[:,:,0]
        m=z[ids].reshape(8,2,2,-1)
        def cos(a,b):
            dot=(a*b).sum(-1)
            return dot/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
        same=cos(m[:,0],m[:,1]).mean(1)
        flip=cos(m[:,0],m[:,1,::-1]).mean(1)
        result[key]=dict(same=ci(same),flip=ci(flip),loss=ci(same-flip))
    names=read(f/'labels.json');i14=names.index('early14')
    z=y['B'].argmax(-1);q=p['B'][i14].argmax(-1)
    def hist(x):return np.bincount(x,minlength=11).tolist()
    result['winner']=dict(native=hist(z),pred=hist(q),hit=int((z==q).sum()),changed=int((z[::2]!=z[1::2]).sum()),predChanged=int((q[::2]!=q[1::2]).sum()))
    group_pred={}
    for v in ['K','S','W','signed','route']:
        x=y[v].astype(float);ops=p[v]
        if v=='route':x=cen(x);ops=cen(ops.astype(float))
        else:x=x[:,1:];ops=ops[:,:,1:]
        def residual(z):
            h=z.reshape(40,32,-1)
            return h[:20]-h[20:]
        r=residual(x)
        def red(u):return np.square(u).reshape(20,-1).sum(1)
        den=red(r)
        group_pred[v]={key:ci(den-red(r-residual(yhat)),den)for key,yhat in zip(names,ops)if key in ['early0','early14','lex14','early8']}
    result['paired']=group_pred
    write(R/f'{tag}_letters.json',result)
    print(tag,result['winner'],flush=True)
    for key in ['K','S','P','W','signed','route','B']:
        print(key,[round(result[key][j][0],4)for j in ['same','flip']],np.round(group_pred.get(key,{}).get('early14',[]),4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:diag(tag)
