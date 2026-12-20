"""Post hoc localization on literal genus prefixes. No species suffix is available at that position."""
from p4516_transfer import *
P16=ROOT16/'prefix'
def prefix16(q,log):
    m=layout16();a=m['a'];z,full,base,alt=ledger16(m)
    signal=np.load(L16/'local'/'scores.npy',mmap_mode='r')
    need(book(L16)['order']==digest([list(u)for u in m['keys']]),'keys')
    rows=[i for i,x in enumerate(m['alt'])if x['kind']=='syn' and x['sameGenus']=='False' and x['name'].split()[1]==x['taxon'].split()[1]]
    s=[m['alt'][i]for i in rows];js=np.array([v['j']for v in s])
    groups=sorted({group16(m,j)for j in js});fam=[f for f,g in groups]
    wt=np.zeros((len(groups),len(rows)))
    for p,k in enumerate(groups):
        ids=sorted({j for j in js if group16(m,j)==k})
        for j in ids:wt[p,js==j]=1/(len(ids)*(js==j).sum())
    g0=base[js,0];g1=np.array([[m['ids'][v['name'].split()[0],f]for f in (1,4)]for v in s])
    h0=full[js,0][:,[1,4]];h1=alt[rows][:,[1,4]]
    raw=zero16(z[:,:11].astype(float));y=raw[h1]-raw[h0]
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    sources={v['text']:v for d in [DG,OD,D16]for v in read(d/'questions.json')}
    s0=read(DG/'questions.json');r=read(OD/'questions.json');frames=templates16(r[0]['i'],s0,r)
    mismatches=[];ex=0
    def encoded(i):
        name,f=m['keys'][i];v=frames[f];t=v['text'].replace(v['taxon'],name)
        u=sources[t];need(u['ids']==tok.encode(t,add_special_tokens=False).ids,'tokenized')
        return u
    for i in range(len(rows)):
        for k in range(2):
            for gi,hi in [(g0[i,k],h0[i,k]),(g1[i,k],h1[i,k])]:
                u,v=encoded(gi),encoded(hi);n=u['pos'][0]+1
                ex+=1
                if not (n<=v['pos'][0] and u['ids'][:n]==v['ids'][:n]):mismatches.append([int(gi),int(hi)])
    need(not mismatches,'prefix incompatibility')
    # Reject accidental cross-family sharing of old, new or swapped genus strings.
    by=defaultdict(set)
    for v in s:
        for name in (v['genus'],v['name'].split()[0]):by[name].add(v['family'])
    duplicates={name:sorted(fs)for name,fs in by.items()if len(fs)>1}
    need(not duplicates,'family overlap')
    log('prefix',1,5)
    ledger=[];profiles=[];est={}
    def moments(u,t):
        return wt@np.column_stack([(u*u).mean(-1),(u*t).mean(-1),(t*t).mean(-1)])
    def out(s):
        return estimate16(s,fam)[0]
    def quick(v):
        other=np.not_equal.outer(fam,fam).astype(float)@v
        k=np.maximum(other[:,1]/np.maximum(other[:,0],1e-12),0.)
        return float((2*k*v[:,1]-k*k*v[:,0]).sum()/v[:,2].sum())
    def triple(r):return [float(r[0]),*np.quantile(r[1:],[.025,.975]).tolist()]
    for n,(name,src0,dst)in enumerate([('NP_NP',0,0),('PN_PN',1,1),('NP_PN',0,1),('PN_NP',1,0)]):
        t=y[:,dst];old=raw[g0[:,src0]];new=raw[g1[:,src0]]
        forms={'actual':new-old}
        f=np.array(fam);p=np.array([x['family'] for x in s])
        mat=(p[:,None]!=f[None,:]).astype(float)@wt
        mat/=mat.sum(1,keepdims=True)
        forms['oldOnly']=mat@new-old;forms['newOnly']=new-mat@old
        moments0=moments(forms['oldOnly'],t)
        moments0[:,0]+=wt@((mat@(new*new)-(mat@new)**2).mean(1))
        stats={'randomNew':out(moments0)}
        for position,role in [(0,'genusEnd'),(3,'answer')]:
            diff=zero16(signal[:,g1[:,src0],position].astype(float)-signal[:,g0[:,src0],position].astype(float))
            for label,which in [('Early',slice(20,28)),('Late',slice(33,40))]:forms[role+label]=diff[which].mean(0)
            for l,u in enumerate(diff):profiles.append(dict(layout=name,role=role,hs=l,R=quick(moments(u,t))))
        stats.update({key:out(moments(v,t)) for key,v in forms.items()})
        ref=next(r for r in readcsv16(T16) if r['scope']=='preserved' and r['layout']==name and r['method']=='generic')
        need(abs(float(ref['R'])-stats['actual'][0])<1.e-10,'cross reduction')
        for key,r in stats.items():
            v=triple(r);gap=triple(stats['actual']-r)
            ledger.append(dict(layout=name,method=key,R=v[0],low=v[1],high=v[2],gap=gap[0],lowerGap=gap[1],upperGap=gap[2]))
        est[name]={key:triple(v) for key,v in stats.items()}
        log(name,n+2,5)
    return dict(results=est,overlap=duplicates,checked=ex,mismatches=mismatches),ledger,profiles
if __name__=='__main__':stage16(P16,prefix16,dict(
    after='Exploration conditional on high P4516 generic transfer. 119 alias changes with shared epithet only. Same outcome and held-out slope as transfer. No chosen layer tests.',
    controls='Use other-family mean new genus in place of real new genus given true old, and conversely mean old given new. Random replacement uses expected squared error (mean of x^2), not squared expected x. Means are frozen from observed unlabeled controls outside target family. Family resampling refits slopes, not control means. Require observed score gain >.05 with lower >0 over all controls for incremental predictive information. No mechanism claim.',
    position='Verify each exact tokenizer prefix through the genus including its last subtoken, old and new names and both layouts. Compare last genus token (no epithet yet, PN flower visible, NP not yet) vs last answer position on generic-only input. Freeze hs20..27 and hs33..39, exact final control, all single-layer profiles purely descriptive. No training on botanical references. CPU 900s 100MiB.'),[A16,G16,L16,T16],['p4516_data.py','p4516_field.py','p4516_transfer.py'])
