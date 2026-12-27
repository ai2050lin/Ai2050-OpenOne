"""Check forecast equations independently in CPU float64. Verify donor and metric semantics."""
from p4680_metrics import *
from p4680_mechanism import revised

def check(tag):
    rows,z,anon,arms,site,preds,keys=load(tag)
    revised(tag,arms,site)
    paths=B/tag[0],B/(tag[0]+'t')
    test,dev=paths
    result={}
    for k in [0,8,20]:
        def norm(x):
            return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1e-12)
        v,u=[norm(np.load(p/f'x{k}.npy').astype(float)) for p in paths]
        use=read(test/f'forecast{k}.json')['active']
        assert use==(np.linalg.norm(u-u.mean(0),axis=2).max(0)>1e-5).tolist()
        x,y=[norm(z-u.mean(0))*np.array(use)[None,:,None] for z in (v,u)]
        del v,u
        def kernel(x,count):
            c=sum(x[:,j]@y[:,j].T for j in range(count))/count
            return .5*c*(1+c)
        a=np.load(dev/'targets.npy').astype(float)
        for name,count in [('joint',5),('bag',2)]:
            estimated=a.mean(0)+kernel(x,count)@np.linalg.solve(kernel(y,count)+.1*np.eye(len(a)),a-a.mean(0))
            error=abs(estimated-preds[name+str(k)])
            result[name+str(k)]=[float(error[:,:110].max()),float(error[:,110:].max())]
            assert error[:,:110].max()<.005 and error[:,110:].max()/max(1,abs(estimated[:,110:]).max())<.005
        del x,y
    stats=read(B/f'{tag}_summary.json')
    report=read(B/f'{tag}_mechanism.json')
    table=read(B/'revised.json')[tag]
    tokenizer=Tokenizer.from_file(str((Q if tag=='qwen' else G)/'tokenizer.json'))
    mat=materials(False)
    counts={key:[0,0] for key in ('A','joint','R','half','noise')}
    contrast=[]
    extra=[]
    for i,r in enumerate(rows):
        assert tokenizer.encode(r['text']).ids==r['ids']
        assert r['name']==rows[i^1]['name'] and r['inner']!=rows[i^1]['inner']
        if r['kind']!='material':continue
        old,new=(r['inside'],r['outer']) if r['inner'] else (r['outer'],r['inside'])
        def score(arm):
            s=arms[arm][i]
            return s[new]-max(v for k,v in enumerate(s) if k!=new)
        if old==z[i].argmax():
            for key in counts:
                if old!=new:counts[key][0]+=int(score(key)>0)
                else:counts[key][1]+=int(score(key)<0)
        if old==new:continue
        def inspect(index):
            v=rows[index]
            assert v['inner']==r['inner'] and v['order']==r['order']
            return (v['inside'],v['outer']) if r['inner'] else (v['outer'],v['inside'])
        ut,sc,uc,ts=map(inspect,site['donors'][i,:4])
        assert ut[0]==uc[0] and ut[1]==new and sc[0]==old and sc[1]==uc[1] and ts==(new,old)
        assert len(set([old,new,*uc]))==4
        contrast.append(score('ut')-score('uc'))
        if table[i] is None:continue
        extra.append(.5*(score('equal1')+score('equal2')-score('other1')-score('other2')))
        def tokens(r):
            return set.union(*(set(tokenizer.encode(' '+mat[r['group']][r[k]][0],add_special_tokens=False).ids) for k in ('a','b')))
        for j in (0,2):
            hit,miss=table[i][j:j+2]
            assert inspect(hit)[0]==inspect(miss)[0] and inspect(hit)[1]==new and inspect(miss)[1] not in (old,new)
            assert not tokens(r)&(tokens(rows[hit])|tokens(rows[miss]))
    assert counts==stats['material']['protect']['counts']
    assert abs(np.mean(contrast)-stats['material']['contrasts']['sameTarget']['all'][0])<1e-7
    assert abs(np.mean(extra)-report['transfer']['different'][0])<1e-7
    assert len(set(site['ids'].ravel()))==128
    assert np.array_equal(np.load(test/'plus_products.npy')[:,site['ids'][0]],site['plusDelta'])
    write(B/f'{tag}_audit.json',dict(cpu=result,counts=counts,main=len(contrast),extra=len(extra)))
    print(tag,result,counts,len(contrast),len(extra),flush=True)

if __name__=='__main__':
    old.verify(B/'extra_lock.json')
    for tag in sys.argv[1:] or models:check(tag)
