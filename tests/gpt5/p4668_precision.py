"""Post-hoc Monte Carlo stability of near-zero endpoints, no refitting."""
from p4668_eval import *
def robust(tag):
    raw,r,obj,fam,kind,gold=extract(tag)
    names=list(raw['names'])
    h=np.where((kind=='plant')&(r==2)&(fam!='null'))[0]
    q=h+1
    def sums(k,key,read):
        vals=axis(raw[f'b{k}d5'].astype(float),read)
        individual=vals[names.index(key+'0')]-vals[0]
        delta=individual[h]-individual[q]
        swapped=vals[names.index(key+'3'),q]-vals[0,q]-vals[names.index(key+'1'),h]+vals[0,h]
        top=.5*((delta+swapped)*delta).sum(1)
        bottom=(delta**2).sum(1)
        return np.array([[top[fam[h]==family].sum(),bottom[fam[h]==family].sum()]for family in np.unique(fam[h])])
    report={}
    for read in ['red','color']:
        pieces=np.stack([sums(k,key,read) for k in [20,34]for key in [f'from{k}_','rot0_','rot1_','rot2_']],1)
        n=len(pieces)
        def contrast(w):
            coeff=(w@pieces[...,0])/(w@pieces[...,1])
            return coeff[:,4]-coeff[:,0]-(coeff[:,5:]-coeff[:,1:4]).mean(1)
        point=contrast(np.ones((1,n)))[0]
        omit=contrast(1-np.eye(n))
        rng=np.random.default_rng(466805)
        draws=np.concatenate([contrast(rng.multinomial(n,[1/n]*n,2500)) for _ in range(40)])
        report[read]=dict(point=float(point),ci=np.quantile(draws,[.025/6,1-.025/6]).tolist(),
                          leave_one_range=[float(omit.min()),float(omit.max())])
    assert abs(report['red']['point']-read_json(tag)['primary']['net5'][0])<1e-8
    write(B/(tag+'_precision.json'),report)
def read_json(tag):
    return read(B/(tag+'_summary.json'))
if __name__=='__main__':
    check_write(B,1<<25)
    for tag in sys.argv[1:]:robust(tag)
