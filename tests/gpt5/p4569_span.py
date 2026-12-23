"""Paired location and metric controls for P4569. No additional forward pass."""
from p4569_analyze import *
from p4569_reuse import decode
dest=U/'span'

def run():
    check_write(U,8*2**20)
    dest.mkdir()
    save(dest/'plan.json',dict(script=sha(Path(__file__)),start=clock(),
        method='Post-hoc to separate last-piece squared overlap from signed sum retrieval. Exact P4560 hs8 field, F/E each evaluated with both sides in the same space, same held families and means. Test full sum vs last, preceding sum, first, magnitude, native signed. Include F-E as diagnostic only. Primary contrast: centered whole vs last, and signed whole vs absolute before centering. Same 42 strict, and 179, both directions, paired family resampling. Exposed cohort.'))
    path=B/'early/local/state8.npy'
    check(path,jsonread(path.parent/'index.json')['files'][path.name])
    m=np.load(path,mmap_mode='r')
    ix=np.arange(len(inputs));last=np.array([r['pos'][5]for r in inputs])
    start=np.array([r['pos'][4]for r in inputs])
    pool8=np.load(B/'early/local/pool8.npy')[:,:2].astype(float)
    prev=np.load(B/'retrieve/local/field.npz')
    final=decode(m[ix,:,last]).astype(float)
    first=decode(m[ix,:,start]).astype(float)
    need(np.array_equal(first[:,0],first[:,1]),'first piece visibility')
    all_hits={}
    for typ,x in [('sum',pool8),('last',final),('prior',pool8-final),('first',first),('absSum',abs(pool8)),('absLast',abs(final))]:
        for j in range(2):
            raw=unit(x[:,j].reshape(334,4,-1))
            z=center(raw)
            tag=typ+'_'+'FE'[j]
            hit,gap,_=lookup(z,z)
            all_hits[tag]=hit
            if typ=='sum':
                need(np.array_equal(hit,prev['FE'[j]+'8_near_other']),'reproduction')
            report('center','hit',tag,hit,True)
            report('center','gap',tag,gap)
            report('native','hit',tag,lookup(raw,raw)[0])
    report('center','hit','sumDelta',score(pool8[:,0]-pool8[:,1])[0],True)
    for key in ['last_F','prior_F','absSum_F','sum_E','first_F']:
        report('contrast','hit','sum_F-'+key,all_hits['sum_F']-all_hits[key],True)
    report('contrast','hit','last_F-last_E',all_hits['last_F']-all_hits['last_E'],True)
    with (dest/'stats.csv').open('w',newline='',encoding='utf8')as f:
        c=csv.DictWriter(f,fieldnames=stats[0]);c.writeheader();c.writerows(stats)
    save(dest/'index.json',{f.name:sha(f)for f in dest.iterdir()})
    print(clock(),len(stats),'rows; single-token rows',sum(start==last))
if __name__=='__main__':run()
