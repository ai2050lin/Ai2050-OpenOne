"""Generic change and species residual. Bootstrap refits including out-of-family calibration."""
from p4516_data import *
def estimate16(values,groups):
    # The three columns per genus are E[X^2], E[XY], E[Y^2].
    f,ix=np.unique(groups,return_inverse=True)
    w=draw14(f)
    moment=np.stack([np.bincount(ix,weights=v) for v in values.T],1)
    a,b0,c=moment.T
    sa,sb,sc=(w@moment).T
    beta=np.maximum(0,(sb[:,None]-w*b0)/np.maximum(sa[:,None]-w*a,1e-12))
    gain=(w*(2*beta*b0-beta*beta*a)).sum(1)/sc
    return gain,(2*sb-sa)/sc,beta[0][ix]
def range16(z):return [float(z[0]),*np.quantile(z[1:],[.025,.975]).tolist()]
def contrast16(m,scope,rows,truth,early,late,full,base,alias):
    a=m['a'];alt=m['alt'];groups=defaultdict(list)
    for h in rows:groups[alt[h]['j']].append(h)
    idx=np.array([alt[h]['j'] for h in rows])
    target=alias[rows][:,[1,4]]
    new=np.array([[m['ids'][alt[h]['name'].split()[0],f] for f in (1,4)]for h in rows])
    f0=full[:,0][:,[1,4]];g0=base[:,0]
    center=truth[target]-truth[new]
    change=truth[target]-truth[f0[idx]]
    x={'generic':truth[new]-truth[g0[idx]]}
    jlist=defaultdict(list)
    for j in range(len(a)):jlist[group16(m,j)].append(j)
    for mode,s in [('early',early),('late',late),('final',truth)]:
        x[mode]=s[f0]-s[g0]
    js=sorted(groups);genus=sorted({group16(m,j)for j in js})
    fam=[k[0] for k in genus];addresses=defaultdict(list)
    for h,j in enumerate(idx):addresses[group16(m,j),j].append(h)
    weights=np.zeros((len(genus),len(idx)))
    for t,g in enumerate(genus):
        sub=[j for j in js if group16(m,j)==g]
        for j in sub:weights[t,addresses[g,j]]=1/(len(sub)*len(groups[j]))
    need(np.allclose(weights.sum(1),1),'nested means')
    lines=[];diagnostics=[]
    for pattern,src0,dst in [('NP_NP',0,0),('PN_PN',1,1),('NP_PN',0,1),('PN_NP',1,0)]:
        fit={};info={}
        for method in ['generic','final','early','late','wrong','wrongFinal']:
            generic=method=='generic'
            y=(change if generic else center)[:,dst]
            if method.startswith('wrong'):
                vec=x['final' if method=='wrongFinal' else 'late']
                neg=[vec[[k for k in jlist[group16(m,j)]if k!=j],src0]for j in idx]
                dot=np.array([(v*y[h]).mean()for h,v in enumerate(neg)])
                square=np.array([np.square(v).mean() for v in neg])
            else:
                v=x[method][:,src0] if generic else x[method][idx,src0]
                dot=(v*y).mean(-1);square=(v*v).mean(-1)
            s=weights@np.stack([square,dot,(y*y).mean(-1)],1)
            gain,one,coef=estimate16(s,fam);fit[method]=gain;info[method]=(one,s,coef)
            for (f,g),r,t in zip(genus,s,coef):
                diagnostics.append(dict(scope=scope,layout=pattern,method=method,family=f,genus=g,x2=float(r[0]),xy=float(r[1]),y2=float(r[2]),beta=float(t)))
        for mode,v in fit.items():
            one,s,coef=info[mode];ctrl='wrongFinal' if mode=='final' else 'wrong'
            row=dict(scope=scope,layout=pattern,method=mode,aliases=len(rows),subjects=len(js),genera=len(genus),families=len(set(fam)))
            for name,r in [('R',v),('unit',one),('vsWrong',v-fit[ctrl] if mode in ['late','final'] else None),('vsEarly',v-fit['early'] if mode in ['late','final'] else None)]:
                r=range16(r)if r is not None else ['','','']
                for key,z in zip(['','Low','High'],r):row[name+key]=z
            row.update(beta=float(coef.mean()),effective=float(s[:,2].sum()**2/(s[:,2]@s[:,2])))
            lines.append(row)
    return lines,diagnostics
def transfer16(q,log):
    m=layout16();a=m['a'];z,full,base,alias=ledger16(m);raw=zero16(z[:,:11].astype(float))
    signal=np.load(L16/'local'/'scores.npy',mmap_mode='r')
    need(book(L16)['order']==digest([list(u)for u in m['keys']]),'key')
    early=zero16(signal[20:28,:,3].mean(0,dtype=float));late=zero16(signal[33:40,:,3].mean(0,dtype=float))
    primary=[];other=[];same=[]
    for i,v in enumerate(m['alt']):
        if v['kind']!='syn':continue
        if v['sameGenus']=='True':same.append(i);continue
        (primary if v['name'].split()[1]==v['taxon'].split()[1] else other).append(i)
    stats={};table=[];diag=[]
    for k,(scope,x)in enumerate([('preserved',primary),('changed',other),('strict',[j for j in primary if a[m['alt'][j]['j']]['strict']])]):
        if len({a[m['alt'][j]['j']]['family'] for j in x})<5:continue
        log(scope,k,3)
        rows,d=contrast16(m,scope,x,raw,early,late,full,base,alias)
        table.extend(rows);diag.extend(d)
        def check(key):
            return all(t['genera']>=20 and t['families']>=10 and t['R']>.10 and t['RLow']>0 and
                (key=='generic' or (t['vsWrong']>.05 and t['vsWrongLow']>0 and t['vsEarly']>.05 and t['vsEarlyLow']>0)) for t in rows if t['method']==key)
        stats[scope]=dict(generic=check('generic'),late=check('late'),final=check('final'))
    return dict(gates=stats,sameGenusExcluded=len(same),primary=len(primary),other=len(other)),table,diag
if __name__=='__main__':stage16(T16,transfer16,dict(primary='P4516 field forecast before GPU. Only genus switch + identical, case-sensitive epithet. Separate new-genus plus new epithet and strict sensitivity. No claim this controls spelling or generic-only prompt realism. Within each register and form remove color mean. Target full new binomial minus original vs bare new genus minus original. Residual target full new binomial minus bare new genus. Predict from old full minus bare genus at native last, hs33..39 or hs20..27. Other residual baseline compares all other plants in original genus, one at a time, equal weights, separately fitted gain.',
   estimation='Within species average moments over synonyms. Within genus average species. Other-family calibration, nonnegative slope and unit. Report both form directions separately incl unchanged. R=1-SSE/SST relative to zero, refit after family bootstrap 4000 draws. Both directions and same form must pass. No test on low-support subsets as confirmation. CPU 900s 100MiB.'),[A16,G16,L16],['p4516_data.py','p4516_field.py'])
