from p4619_solve import *
def main():
    check_write(N,1<<22)
    d=verified19('ablate1')
    y=np.load(d/'scores.npy').astype(float)
    conditions=read(d/'conditions.json')
    result={};u=[]
    for j,tag in enumerate(['all','name','suffix']):
        c=conditions[j::3]
        assert all(v['mode']==j for v in c)
        energy=np.array([v['energy']for v in c]).reshape(-1,2,2,3)
        a=y[1+2*j:3+2*j].transpose(1,0,2,3)
        def rel(x):
            return np.stack([x[:,r][:,[k^r for k in range(16)]]for r in [0,1]],1)
        ok=rel(a.argmax(-1)==new[test,None,None])
        same=rel(a.argmax(-1)==y[0].argmax(-1)[:,None])
        delta=rel(a-y[0,:,None])
        gain=delta[np.arange(51),...,new[test]]-delta[np.arange(51),...,g[test]]
        change=gain[:,:,[8,10]].mean((1,2))
        u.append(change)
        train=ok[:,:,[0,2]].all(-1);ask=ok[:,:,[8,10]].all(-1)
        safe=same[:,:,[1,3,4,5,6,7,9,11,12,13,14,15]].all(-1)
        result[tag]=dict(gain=ci(change,test),ratio=float(np.median([v['ratio']for v in c])),rank=float(np.mean([v['rank']for v in c])),
           train=int(train.sum()),ask=int(ask.sum()),unsafe=int((~safe).sum()),leaf=int((~same[:,:,12:]).sum()),neighbor=int((~same[:,:,[9,11]]).sum()),
           srcLeaf=int((~same[:,:,4:8]).sum()),success=int((train&ask&safe).sum()),two=int((train&ask&safe).all(1).sum()),
           q6energy=energy.mean((0,1,2)).tolist())
    result['nameMinusAll']=ci(u[1]-u[0],test);result['nameMinusSuffix']=ci(u[1]-u[2],test)
    print(result);write(N/'route.json',result)
if __name__=='__main__':main()
