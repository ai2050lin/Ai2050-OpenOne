from p4590_compare import *
def read():
    d=verify90('order1')
    check(D/'order.md',jsonread(d.parent/'offline_plan.json')['design']['plan'])
    z=np.load(d/'scores.npz');x=np.load(D/'kv1/local/scores.npz')
    arms=np.array([v['arm']for v in jsonread(d/'cases.json')])
    base=np.array([v['arm']for v in jsonread(D/'kv1/local/cases.json')])
    y={k:z['y'][arms==k].astype(float).reshape(-1,4,11)for k in sorted(set(arms))}
    cut=x['y'][base=='cut'].reshape(-1,4,11)
    lost=(y['R00'].argmax(-1)==label[E,None])&(cut.argmax(-1)!=label[E,None])
    def margin(x):return np.stack([a[:,i]-a[:,j]for a,i,j in zip(x,label[E],ref[E])])
    m={k:margin(v)for k,v in y.items()}
    data=dict(post=float(abs(y['post']-y['R00']).max()),dose=float(z['dose'][:,:,5].max()))
    i=np.where(E==ix9['SAEL6'])[0][0]
    for k in 'RTW':
        idx=[k+j for j in ['00','10','01','11']]
        v,b0,c,h=[m[j]for j in idx];s=stats(v+h-b0-c)
        s['control']=float(abs(x['y'][base==k+k]-y[k+'00'].reshape(-1,11)).max())
        s['rescued']=[int(((y[j].argmax(-1)==label[E,None])&lost).sum())for j in idx]
        s['forms']=(v+h-b0-c).reshape(-1,2,2).mean((0,2)).tolist()
        s['SAEL6']={j:[HUES[t]for t in y[j][i].argmax(-1)]for j in idx}
        data[k]=s
    print(data);save(D/'order.json',data)
if __name__=='__main__':read()
