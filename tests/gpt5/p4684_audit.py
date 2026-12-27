"""CPU cross-checks independent of GPU implementation and bootstrap code."""
from p4684_panel import *
from itertools import combinations

def mobius(z):
    return {f'{mask:04b}':sum((-1)**((j&mask).bit_count())*v for j,v in enumerate(z))/16 for mask in range(16)}

def verify(tag):
    prefixes=[tag[0]+part for part in ['t','','i']]
    maxes={}
    for p in prefixes:
        d=B/p
        for file,h in read(d/'done.json').items():assert sha(d/file)==h
        plan=read(d/'plan.json')
        assert plan['tag']==tag and plan['offline'] and plan['seal']==sha(B/'seal.json')
        errs=read(d/'audit.json')['errors']
        for key,val in errs.items():assert val<(.001 if key.startswith('scale') or key=='local' else .005)
        maxes[p]=max(errs.values())
    data=read(B/f'{tag}.json')
    assert len(data)==832
    for name,n in [('route',832),('dose',352)]:
        with open(B/f'{tag}_{name}.csv',encoding='utf-8-sig') as file:rows=list(csv.DictReader(file))
        assert len(rows)==n
        root=B/(tag[0]+('i'if name=='dose'else ''))
        grid=np.load(root/'arms.npz')
        report=read(B/f'{tag}_{name}.json')
        for key,matrix in grid.items():
            values=[]
            for row,scores in zip(rows,matrix):
                sample=data[int(row['row'])]
                assert sample['text']==row['input']
                z=scores.tolist()
                target=z.pop(sample['goal'])
                margin=target-max(z)
                assert abs(margin-float(row[key]))<1e-6
                if sample['group']<32:values.append(margin)
            assert len(values)==report['n']
            assert abs(np.mean(values)-report['arms'][key]['m'][0])<1e-6
            assert sum(v>0 for v in values)==report['arms'][key]['wins']
    z=np.stack([grid0[:512].astype(float)for grid0 in [np.load(B/tag[0]/'arms.npz')[f'{i:04b}']for i in range(16)]])
    reverse=np.arange(512)^4
    mismatch=float(abs(z-z[::-1,reverse,:]).max())
    assert mismatch<.005
    ix=np.arange(512)
    s=[r['source']for r in data[:512]]
    t=[r['goal']for r in data[:512]]
    pair=z[:,ix,t]-z[:,ix,s]
    assert abs(pair+pair[::-1,reverse]).max()<.005
    v=z.copy()
    v[:,ix,t]=-np.inf
    multi=z[:,ix,t]-v.max(-1)
    penalty=pair-multi
    assert penalty.min()>=0
    fixed=mobius(pair.mean(1))
    comp=mobius(multi.mean(1))
    assert max(abs(val)for k,val in fixed.items()if k.count('1')%2==0)<.005
    def three(d):
        return d[15]-d[14]-d[9]-d[7]+d[8]+d[6]+d[1]-d[0]
    def interaction(d):
        return d[14]-d[8]-d[6]+d[0]
    summary=read(B/f'{tag}_extra.json')
    for metric,vals in [('comp',multi),('fixed',pair)]:
        assert abs(three(vals).mean()-summary[metric]['H_record_Q'][0])<1e-6
    results=dict(errors=maxes,mirror=mismatch,fixed=fixed,boundary=comp,
        interactions={key:[float(interaction(d).mean()),float(three(d).mean())]for key,d in
            [('two',pair),('eleven',multi),('penalty',penalty)]},
        penalty=penalty.mean(1).tolist())
    for k,key in [(0,'two'),(1,'eleven')]:
        a=results['interactions'][key]
        print(tag,key,'two-factor',a[0],'three-factor',a[1])
    write(B/f'{tag}_audit.json',results)

if __name__=='__main__':
    for nm in ['seal','dose_lock','forecast_lock']:old.verify(B/(nm+'.json'))
    for tag in sys.argv[1:] or models:verify(tag)
