"""Recover all eight receiver configurations with fixed axes. Resample entire genera."""
from p4730_panel import *
import functools
pairs=read(R/'pairs.json')
N=len(pairs)
fresh=np.array([p['fresh']for p in pairs])
hold=np.array([p['hold']for p in pairs])
diff=np.array([p['diff']for p in pairs])
genus=np.array([p['genus'] for p in pairs])
@functools.lru_cache(maxsize=2)
def weights(key):
    n=len(set(key))
    return np.vstack([np.ones(n),np.random.default_rng(4730).multinomial(n,np.full(n,1/n),20000)]).astype('f8')
def stats(g,ratios):
    # dict of numerator/denominator vectors per item
    unq,idg=np.unique(g,return_inverse=True)
    a=np.stack([v for vs in ratios.values()for v in vs],axis=-1)
    b=np.zeros((len(unq),a.shape[1]))
    np.add.at(b,idg,a)
    m=weights(tuple(unq))@b
    v=m[:,::2]/np.maximum(1e-28,m[:,1::2])
    ci=np.vstack([v[:1],np.quantile(v[1:],[1/120,119/120],axis=0)]).T
    assert np.isfinite(ci).all()
    return dict(zip(ratios,ci.tolist()))
def dot(x,y):
    return (x*y).reshape(len(x),-1).sum(1)
def ss(x):return dot(x,x)
def sub(a,b):return (ss(a)-ss(a-b),ss(a))
def data(d,mode,stage=-1):
    z=np.load(d/f'{mode}.npy',mmap_mode='r')[stage]
    a=z.reshape(2,-1,*z.shape[1:]).astype(float)
    y=center((a[:,1::2]-a[:,2::2])[...,words]*.5)
    # groups of 2 rows. swapS, probe type, row pair, side, direction, word
    return y.reshape(2,-1,4,z.shape[1]//2,2,15).transpose(0,1,3,4,2,5)
def predict(d,raw):
    # Y half contrast per pair/form/template
    y=(raw[0,0,:,0]-raw[0,0,:,1]).reshape(N,2,2,4,15)*.5
    f=dict(np.load(d/'forecast.npz'))
    res={}
    for label,m,q in [('main',fresh,1),('reported',fresh,0),('hold',hold,1),('same',fresh&~diff,1),('different',fresh&diff,1)]:
        yy=y[m,:,q]
        z=ss(yy)
        errors={k:ss(yy-a[m,:,q]) for k,a in f.items()}
        gains={k:(z-v,z)for k,v in errors.items()}
        gains.update({'vs_'+k:(v-errors['cross14'],v)for k,v in errors.items()if k in ('lex','cross0','pool14','last14','both14')})
        gains['cross14_c']=sub(center(yy[...,:11]),center(f['cross14'][m,:,q,...,:11]))
        res[label]=stats(genus[m],gains)
    return res
def coord(doc):
    eq=np.array(doc['eq'])
    assert np.array_equal(eq[::2]+1,eq[1::2])
    return eq[::2]//2
def decomp(raw,ids):
    x,e,r,n1,n2=raw[0,:,ids].swapaxes(0,1)
    common=lambda y:(y[:,0]+y[:,1])*.5
    gap=lambda y:(y[:,0]-y[:,1])*.5
    items={}
    for label,fn in [('all',lambda y:y),('common',common),('gap',gap),('colorGap',lambda y:gap(center(y[...,:11])))]:
        a,b,c=map(fn,(x,e,r));den=ss(a)
        items[label+'_E']=sub(a,b)
        items[label+'_R']=sub(a,c)
        items[label+'_sum']=(ss(a-b-c),den)
        items[label+'_netR']=(dot(a,c),den)
        items[label+'_opp']=((dot(a,c)<0).astype(float),np.ones(len(a)))
        items[label+'_energyR']=(ss(c),den)
        for k,n in enumerate((n1,n2)):items[label+'_random'+str(k)]=(ss(fn(n)),den)
    items['gap_share']=(ss(gap(x)),ss(common(x))+ss(gap(x)))
    return stats(genus[ids//4],items)
def factorial(d,doc,own):
    # first index of the binary code is terminal state (bit 0), then name KV, then question cache
    eq=coord(doc);g=genus[eq//4]
    nm=data(d,'name');ko=data(d,'K');vo=data(d,'V')
    fixed=own[:,:3][:,:,eq]
    def row(j):
        s0,n,q=j&1,(j>>1)&1,j>>2
        return (fixed if n==q else nm)[s0^q,:,:,q]
    cells=np.stack([row(j)for j in range(8)])
    w=np.array([[(-1)**((a&b).bit_count())for b in range(8)] for a in range(8)])
    vals=(w@cells.reshape(8,-1)/8).reshape(cells.shape)
    gap=(cells[0]-cells[7])*.5
    assert abs(gap-vals[[1,2,4,7]].sum(0)).max()<1e-10
    results={}
    for k,name in enumerate(['X','E','R']):
        y=gap[k];z=ss(y);v=vals[:,k]
        items={nm:(dot(q,y),z)for nm,q in zip(['S','N','T','SNT'],v[[1,2,4,7]])}
        for lab,i in [('S',1),('N',2),('T',4),('SNT',7)]:
            items['rec_'+lab]=sub(y,v[i])
        items['adv']=(dot(v[1]-v[2],y),z)
        energy=np.array([ss(q)for q in v[1:]])
        for label,arr in zip(['S','N','SN','T','ST','NT','SNT'],energy):
            items['energy_'+label]=(arr,energy.sum(0))
        for j0 in [1,2,4,3,5,6]:
            # forward restoration from opposite to first, and reverse, scored relative to diagonal
            a=cells[0,k]-cells[j0,k];b=cells[7,k]-cells[7^j0,k]
            items['rescue'+str(j0)]=(8*z-ss(a)-ss(b),8*z)
        results[name]=stats(g,items)
    # hold recipient S and question T fixed across the 4 name-cache cells
    base=fixed[:,0].transpose(1,0,2,3,4)
    k=ko[:,0].transpose(1,0,2,3,4)-base
    v=vo[:,0].transpose(1,0,2,3,4)-base
    both=nm[:,0].transpose(1,0,2,3,4)-base
    inter=both-k-v
    results['nameKV']=stats(g,dict(K=(dot(k,both),ss(both)),V=(dot(v,both),ss(both)),KV=(dot(inter,both),ss(both)),nonlin=(ss(inter),ss(both)),K_alone=sub(both,k),V_alone=sub(both,v)))
    results['equal']=dict(rows=len(eq),genera=len(set(g)),pairs=len(set(eq//4)))
    results['new']=stats(g[fresh[eq//4]],{lab:(dot(vals[i,0],gap[0])[fresh[eq//4]],ss(gap[0])[fresh[eq//4]])for lab,i in [('S',1),('N',2),('T',4),('SNT',7)]})
    return results
def whole(raw):
    x=raw[:,0]
    z=(x[0,:,0]-x[0,:,1])*.5
    rev=(x[1,:,0]-x[1,:,1])*.5
    s=(z-rev)*.5;p=(z+rev)*.5
    g=genus[np.arange(len(z))//4]
    return stats(g,dict(S=(dot(z,s),ss(z)),prefix=(dot(z,p),ss(z)),adv=(dot(z,s-p),ss(z)),S_only=sub(z,s),prefix_only=sub(z,p)))
def main(tag):
    d=R/tag;doc=read(R/f'{tag}.json')
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    assert sha(d/'forecast.npz')==read(d/'forecast_hash.json')['sha']
    raw=data(d,'own')
    stages=[]
    for j in range(3):
        a=decomp(data(d,'own',j),np.arange(N*4))
        stages.append({k:v[0] for k,v in a.items()})
    out=dict(forecast=predict(d,raw),overall=decomp(raw,np.arange(N*4)),equal=decomp(raw,coord(doc)),
             factorial=factorial(d,doc,raw),whole=whole(raw),stages=stages)
    write(d/'stats.json',out)
    for a in [out['forecast']['main'],out['overall'],out['factorial']['X'],out['factorial']['nameKV']]:
        print(tag,{k:round(v[0],4)for k,v in a.items()if k in ['cross14','both14','pool14','last14','lex','cross0','cross8','all_netR','gap_netR','gap_E','gap_R','gap_share','S','N','T','SNT','K','V','KV']})
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:] or MODELS:main(tag)
