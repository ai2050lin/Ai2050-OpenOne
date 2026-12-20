"""Explicitly address replayed rows and distinguish facts, aliases and truncations."""
from p4516_field import *
def layout16():
    a,old,ix,s,r=bundle16()
    loc={}
    for k,v in enumerate(s):
        m=0 if v['old']<0 else 2;j=v['new'] if m==0 else v['old']
        loc[v['text']]=(m,j)
    new,past,anchors=orderids15(r)
    for j,k in enumerate(new):loc[r[k]['text']]=(1,j)
    for k in past:loc[r[k]['text']]=(2,r[k]['old'])
    fresh=read(D16/'questions.json');reuse=read(D16/'reuse.json')
    lookup={};byname={}
    for h,x in enumerate(fresh+reuse):
        if h<len(fresh):
            need(x['text'] not in loc,'duplicate')
            loc[x['text']]=(3,h)
        key=x['noun'],x['form'];lookup[key]=loc[x['text']];byname[key]=x
    main={}
    for j,i in enumerate(ix):
        for k in range(2):
            for f,v in enumerate([s[i*4+k],s[i*4+k+2],*r[6*j+k:6*j+6:2]]):
                need(v['code']==a[j]['code'] and v['name']==['taxon','common'][k],'main')
                key=a[j][v['name']],f;main[key]=loc[v['text']]
                if key in lookup:need(main[key]==lookup[key],'key')
                lookup[key]=main[key]
    keys=list(lookup);ids={k:i for i,k in enumerate(keys)}
    idx=np.array([lookup[k] for k in keys]);need(len(keys)==len(set(lookup.values())),'row address')
    meta=dict(a=a,keys=keys,idx=idx,ids=ids,alt=alts16(),heads=heads16(a),y=np.array([v['gold']for v in a]))
    return meta
def join16(m,l=None):
    fn='scores.npy' if l is None else 'hs'+str(l)+'.npy'
    for k,d in enumerate([DG,OD,RD,D16]):
        x=np.load(d/fn,mmap_mode='r');ii,jj=m['idx'].T
        if k==0:y=np.empty((len(ii),*x.shape[1:]),x.dtype)
        y[ii==k]=x[jj[ii==k]]
    return y
def channels16(m):
    ids=m['ids'];a=m['a']
    def pair(name):return [ids[name,f]for f in (1,4)]
    full=np.array([[[ids[v[k],f]for f in range(5)]for k in ['taxon','common']]for v in a])
    base=np.array([[pair(z)for z in names] for names in m['heads']])
    alt=np.array([[ids[x['name'],f]for f in range(5)]for x in m['alt']])
    return full,base,alt
def group16(m,j):
    u=m['a'][j];return u['family'],u['genus']
def aggregate16(items,which,fn):
    g=defaultdict(list)
    for j in which:
        v=items[j];g[v['family'],v['genus']].append(fn(j))
    return np.stack([np.mean(values,0)for values in g.values()]),[k[0]for k in g]
def summarize16(items,which,fn):
    x,f=aggregate16(items,which,fn)
    return dict(n=len(which),genus=len(x),family=len(set(f)),ci=[ci16(v,f) for v in x.T])
def zero16(z):return z-z.mean(-1,keepdims=True)
def ledger16(m):
    z=join16(m)
    full,base,alt=channels16(m)
    need(np.array_equal(z[full[:,:,[1,4]]],base16()),'address rejoin')
    return z,full,base,alt
