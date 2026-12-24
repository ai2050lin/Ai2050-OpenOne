from p4592_base import *
def tables(split,free=False):
    d=verify92('test1'if split=='test'else 'dev1')
    cases=np.load(d/'cases.npy');scores=np.load(d/'scores.npz')
    groups=idx(split);panel=jsonread(D/'panel.json')
    valid=(np.isin(cases[:,0],groups)&(cases[:,2]==free))
    ix0=np.where(valid)[0];g,j,_,a,c,rec,kd,vd=cases[valid].T
    true=np.array([donors(x,y)for x,y in zip(g,j)])
    need(np.array_equal(true[:,0],rec)and np.array_equal(true[np.arange(len(g)),a],kd)and np.array_equal(true[np.arange(len(g)),c],vd),'roles')
    n=2*len(groups);mat=np.full((n,6,6,11),np.nan)
    x=2*np.searchsorted(groups,g)+j
    if split=='old':
        mat[:,:3,:3]=old()[::2]
        select=(a<3)&(c<3)
        need(np.max(abs(mat[x[select],a[select],c[select]]-scores['y'][ix0[select]]))<.0002,'old controls')
        select=~select
    else:select=np.ones(len(g),bool)
    mat[x[select],a[select],c[select]]=scores['y'][ix0[select]]
    orig=scores['full'][(6*groups[:,None]+np.arange(2)).ravel()].astype(float)
    need(np.isfinite(mat).all()and np.max(abs(mat[:,0,0]-orig))<.0002,'grid')
    fam=np.repeat([panel['groups'][v]['family']for v in groups],2)
    return mat,orig,fam,ix0
def spectrum(split,free=False):
    name=split+('_free' if free else '')
    mat,base,fam,ix0=tables(split,free)
    items={'output':cent(mat)}
    if split!='old':
        path=D/('test1' if split=='test'else 'dev1')/'local'
        for l in [8,20,26,32]:
            s=np.load(path/f'local{l}.npy')[ix0].astype(float).reshape(len(fam),6,6,6,11)
            for j,key0 in enumerate(['raw','mass','equal','attention','mlp','post']):
                items[f'B{l}_{key0}']=cent(s[:,:,:,j])
    results={};values={};ranks={}
    for k,z in items.items():
        red,S=spec(z[...,8]-z[...,7],fam);h,T=spec(z,fam,False)
        results[k]=dict(redPurple=red,eleven=h)
        values[k]=T;ranks[k]=S
        if k in ['output','B8_raw','B8_equal','B20_post','B26_post','B32_post']:
            print(name,k,np.round([red['share'][0],*[v[0]for v in red['tails']],h['share'][0],*[v[0] for v in h['tails']]],4))
    save(D/(name+'Spec.json'),results)
    np.savez(D/(name+'Spectrum.npz'),**values,**{'rp'+k:v for k,v in ranks.items()})
    group=idx(split);panel=jsonread(D/'panel.json')['groups']
    with (D/(name+'Grid.csv')).open('w',encoding='utf-8-sig',newline='')as file:
        writer=csv.writer(file);writer.writerow(['family','recipient','recipientName','K','V','RRtop','top','rp','interactionRP',*HUES])
        m=mat[...,8]-mat[...,7];inte=dc(m)
        for x,y,w in itertools.product(range(len(fam)),range(6),range(6)):
            g=group[x//2];j=x%2;names=sum(panel[g]['names'],[]);v=donors(g,j)%6
            writer.writerow([fam[x],panel[g]['ids'][0],names[j],names[v[y]],names[v[w]],HUES[base[x].argmax()],HUES[mat[x,y,w].argmax()],m[x,y,w],inte[x,y,w],*mat[x,y,w]])
if __name__=='__main__':
    for name in sys.argv[1:]:spectrum(name.split('_')[0],'_'in name)
