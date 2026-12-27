"""Post hoc response heatmap, sample inspection and order-specific errors."""
from p4683_atlas import *
def detail(tag):
    d=B/tag[0]
    doc=read(B/f'{tag}.json')
    rows=doc['rows'][:doc['n']]
    group,source,target=labels(rows)
    ix=np.arange(len(rows))
    subset=Group(group,source!=target)
    site=dict(np.load(d/'site.npz'))
    f=np.load(B/f'{tag}_fit.npz')
    ss=site['plus1g']*site['plus1u']-site['g0']*site['u0']
    st=site['plus0g']*site['plus0u']-site['g0']*site['u0']
    alt=np.array([i+(8 if r['b']<2 else -16) if not r['inner'] else i+(24 if r['a']<2 else -48) for i,r in enumerate(rows)])
    def flip(x):
        valid=abs(x)>=.1*f['scale'].reshape(1,-1)
        return ((x*x[alt]<0)&valid&valid[alt])
    flipped,off=map(flip,(ss,st))
    result={}
    for k,mask in [('selected',slice(64)),('control',slice(64,None))]:
        part=lambda x: x[:,mask]
        result[k]=dict(onOnly=int(part(flipped&~off).sum()),offOnly=int(part(~flipped&off).sum()),both=int(part(flipped&off).sum()))
    result['units']=[int(i) for i in f['sel'][0]]
    result['individual']=[int(i) for i in flipped[:,:64].sum(0)]
    # Illustrative row chosen after measuring flips, example distinct from confirmatory outcomes.
    choices=np.where(flipped[:,0]&(ix%8==0))[0]
    y=dict(np.load(d/'arms.npz'))
    pred=dict(np.load(d/'forecast20.npz'))
    result['example']={}
    for i in [8,10,16,18]+([int(choices[0]),int(alt[choices[0]])] if len(choices) else []):
        r=rows[i]
        s,t=source[i],target[i]
        def entry(v):
            a=v[i]
            third=max([j for j in range(11) if j not in [s,t]],key=a.__getitem__)
            rival=max([j for j in range(11) if j!=t],key=a.__getitem__)
            return [colors[a.argmax()],float(a[t]),colors[rival],float(a[rival]),float(a[t]-a[rival]),colors[third]]
        result['example'][str(i)]=dict(text=r['text'],slot=r['slot'],last=len(r['ids'])-1,
            scores={k:entry(y[k]) for k in ['zero','J','order','align','shift','rot','bodyKV','tailKV','allKV','plus','order000','order011','order101','order110','order111']},
            prediction=entry(pred['role'][:,22:33]),unit=[float(site[k][i,0]) for k in ['g0','u0','plus1g','plus1u','plus0g','plus0u']])
    result['independent']={}
    margin=lambda k:endpoint(y[k],source,target)['margin']
    for k in ['order','J','align','shift','allKV','order000','order111','order011']:
        valid=source!=target
        result['independent'][k]=[float(margin(k)[valid&(ix//4%2==j)].mean()) for j in (0,1)]
    # Behaviour and hidden-state comparisons have a common unit of analysis.
    info=lambda k:site['cos_'+k].astype(float)
    result['similarity']=dict(alignMinusShift=subset.stat(info('align')-info('shift')),
      shiftMinusOrder=subset.stat(info('shift')-info('order')),alignMinusOrder=subset.stat(info('align')-info('order')))
    write(B/f'{tag}_detail.json',result)
if __name__=='__main__':
    for tag in sys.argv[1:] or models:detail(tag)
