"""Token-level audit, including overlap with the third guard and Spanish queries."""
from p4653_geometry import *
check_write(B,10<<20)
q=read(B/'qualification.json')
raw=[]
for tag in tags:
    rr=read(B/(tag+'.json'));ds=q['dirs']
    z=np.load(B/(tag[0]+'4')/'binding.npz')['y']
    for i,o in enumerate(ds):
        a,b,c=[rr[6*o[k]:6*o[k]+6]for k in 'abc']
        def ids(r):return set(r['ids'][r['start']:r['end']])
        en=ids(a[0]);zh=ids(a[2])|ids(b[2])
        assert not any(en&set(r['ids'])for r in b+c+a[2:])
        assert not any(zh&set(r['ids'])for r in a[:2]+a[4:]+b[:2]+b[4:])
        for j,r in enumerate(a+b+c):
            hit=zh&set(r['ids'])
            if j not in [2,3,8,9]and hit:
                raw.append(dict(model=tag,index=i,slot=j,ids=sorted(hit),target=a[2]['text'].splitlines()[1],guard=r['text'].splitlines()[1]))
            if not hit:
                assert np.max(abs(z[[3,5],i,j]-z[0,i,j]))<.002
    print(tag,'checked',len(ds)*18)
write(B/'collisions.json',raw)
print(raw)
