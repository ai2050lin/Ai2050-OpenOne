"""Check coverage and stress the apparent signal on reliable, matched and name-linked pairs."""
from p4521_reference import *
def panel21(q,log):
    m,z,f,p,h,tr,te=data21();a=m['a'];y=m['y']
    evidence={x['taxon']:x for x in readcsv16(M21)}
    clean=np.array([evidence[v['taxon']]['flower']==inv.HUES[v['gold']]for v in a])
    strict=np.array([v['strict']for v in a])
    bundle=np.load(V21/'local/panel.npz');X=bundle['x'];pairs=bundle['pairs'];i,j=pairs.T
    ok=bundle['ok'];orient=bundle['orient'];w=winner15(z[f],q)
    good=(w==y[:,None,None]);need(np.array_equal(ok,good.all((1,2))),'behavior')
    alias=m['alt'];aw=winner15(z[channels16(m)[2]],q)
    usable=np.zeros(len(a),bool);passes=np.ones(len(a),bool)
    for k,v in enumerate(alias):
        if v['kind']=='syn':
            r=v['j'];usable[r]=True;passes[r]&=bool((aw[k]==y[r]).all())
    lab=np.load(M20/'local/panel.npz')
    idx=book(M20)['order'].index('hs12')
    resolved=np.zeros(len(a),bool)
    resolved[te]=(lab['science'][:,idx,0]==1).all(1)&(lab['common'][:,idx,0]==1).all(1)
    need(resolved.sum()==118,'name match')
    rel=clean&strict
    masks=dict(all=np.ones(len(i),bool),screened=clean[i]&clean[j],strong=rel[i]&rel[j],alias=usable[i]&usable[j],
        bothNamed=resolved[i]&resolved[j],neitherNamed=~(resolved[i]|resolved[j]),
        uniqueOK=ok[i]&ok[j],strictOK=ok[i]&ok[j]&strict[i]&strict[j],cleanStrictOK=ok[i]&ok[j]&rel[i]&rel[j],
        strongSynOK=ok[i]&ok[j]&rel[i]&rel[j]&usable[i]&usable[j]&passes[i]&passes[j])
    cases=[];rows=[]
    names=lambda v:'|'.join(inv.HUES[u]if u>=0 else '?'for u in v)
    for n,(u,v)in enumerate(pairs):
        entry=dict(family=a[u]['family'],genus=a[u]['genus'],A=a[u]['taxon'],B=a[v]['taxon'],same=bool(y[u]==y[v]),
                   **{k:bool(x[n])for k,x in masks.items()})
        for key,r in [('A',u),('B',v)]:
            entry.update({key+'Name':a[r]['common'],key+'Color':inv.HUES[y[r]],key+'Hits':int(good[r].sum()),key+'Science':names(w[r,0]),
             key+'Common':names(w[r,1]),key+'Clean':bool(clean[r]),key+'Strict':bool(strict[r]),key+'Resolved':bool(resolved[r])})
        cases.append(dict(**entry,margins='|'.join('%.5f'%t for t in orient[n].ravel()) if y[u]!=y[v] else ''))
    log('roster',1,2)
    for key,mask in masks.items():
        for same in [True,False]:
            ix=mask&((y[i]==y[j])==same)
            pairs0=pairs[ix];groups=groups20(m,pairs0)
            meta=dict(scope=key,same=same,pairs=int(ix.sum()),species=len(np.unique(pairs0)),genera=len(groups),families=len({k[0]for k,g in groups}))
            d=orient[ix];correct=ok[i[ix]]&ok[j[ix]]
            meta.update(tenBoth=int(correct.sum()),aligned=int((d>0).all((1,2)).sum())if not same else '',against=int((d<0).all((1,2)).sum())if not same else '')
            metrics=['shared','repeat','rank','net','hitAandB']
            if groups:
                H=bundle['all11'][ix]
                table=np.column_stack([H,(d>0).mean((1,2)),(d>0).all((1,2)).astype(float)-(d<0).all((1,2)),correct])
                D,_=dist21(m,pairs0,table)
                for k,vals in zip(metrics,[D[:,2]/D[:,0],D[:,1]/D[:,0],D[:,4],D[:,5],D[:,6]]):
                    if same and k in ['rank','net']:continue
                    ci21(meta,k,vals)
            for k in metrics:
                for tag in ['', 'Lo','Hi']:meta.setdefault(k+tag,'')
            rows.append(meta)
    log('groups',2,2)
    return dict(evaluation=len(te),clean=int(clean[te].sum()),strict=int(strict[te].sum()),strictClean=int(rel[te].sum()),correct=int(ok[te].sum()),
        strictCleanCorrect=int((ok&rel)[te].sum()),bothNamed=int(resolved.sum()),
        limit='Exposed cases. Retained means no newly incompatible or complex flower field, not extra confirmation. hs12 diagnostic chosen after seeing prior results. Conditioning on model behavior creates selection bias.'),cases,rows
if __name__=='__main__':
    stage21(U21,panel21,'Post hoc coverage audit. Cross P4515 strict flags with additional source compatibility. Count both endpoints correct over 2 names and 5 frames, and all eligible synonyms. Stress cross agreement within separate hs12 name retrieval outcomes and coverage. Empty sets left missing. No use to choose new thresholds or evaluate a candidate editor.',[V21,M21,R21,A21],['p4521_views.py','p4521_reference.py'])
