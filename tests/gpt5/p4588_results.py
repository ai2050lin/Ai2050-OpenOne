from p4588_stats import *
def contrasts(x):
    f,g,s,b,u,v,w,c,r,q,_=np.moveaxis(x,-1,0)
    return dict(m=f,G=f-g,S=f-s,J=f-g-s+b,halfG=f-u,halfS=f-v,halfJ=f-u-v+w,early=f-c,rescueS=r-c,rescueQ=q-c,SminusQ=r-q,earlyJ=f-r-q+c)
def edge():
    check88()
    d=D/'edge1/local';meta=jsonread(d/'index.json');plan=jsonread(d.parent/'offline_plan.json')
    check(d.parent/'offline_plan.json',meta['plan'])
    for k,h in meta['files'].items():check(d/k,h)
    for k in ['selection','protocol']:check(D/(k+('.json'if k=='selection' else '.md')),plan['design'][k])
    need(meta['state']=='completed','gpu')
    raw=np.load(d/'scores.npz');idx=raw['idx'];y=raw['y'].astype('f8');arms=raw['arms'].tolist()
    need(arms==plan['design']['arms'] and idx.tolist()==[[i,j,k]for i in sel['used']for j in range(2)for k in range(2)],'alignment')
    ans=np.full((N,2,2,11,11),np.nan);ans[tuple(idx.T)]=y
    need(np.array_equal(raw['bf'],oldscore()[tuple(idx.T)][:,0,1,0]),'bf match')
    out=dict(topAgree=int((raw['bf'].argmax(-1)==y[:,0].argmax(-1)).sum()),drift=float(abs(y[:,0]-y[:,-1]).max()),arms=arms)
    a,b0,delta=dec(ans)
    alt=(ans[pe].sum(-1)-np.moveaxis(ans[pe],-1,1)[np.arange(n),rare]-np.moveaxis(ans[pe],-1,1)[np.arange(n),major])/9
    scores=[a,b0,delta]+[np.moveaxis(ans[pe],-1,1)[np.arange(n),col]-alt for col in [rare,major]]
    effects={k:contrasts(x) for k,x in zip(['E','C','delta','rareRest','majorRest'],scores)}
    r=catalog();z=np.load(PP);ref={x['id']:i for i,x in enumerate(r)}
    flags={}
    for k in ['cue','possible','strongFlag']:
        flags[k]=np.stack([z[k][[ref[plants[i]['id']]for i in arr]].astype(bool) for arr in (pe,pc)],1)
    same=(length[4*pe]==length[4*pc])&(length[4*pe+2]==length[4*pc+2])
    groups=dict(matched=same,clean=~(flags['cue']|flags['possible']).any(1),strong=flags['strongFlag'].all(1),white=major==9,other=major!=9)
    for label,items in effects.items():
        out[label]={}
        for k,x in items.items():
            xx=x[:,0].mean(1)
            out[label][k]=dict(latin=stat(xx),alias=stat(x[:,1]),cells=x.mean(0).tolist(),
              controlMean=float(np.mean([xx[pc==i].mean()for i in set(pc)])),by={g:[int(m.sum()),float(xx[m].mean()) if m.any() else None] for g,m in groups.items()})
    e=effects['E'];out['holm']=holm(dict(G=-e['G'][:,0],S=e['S'][:,0],J=-e['J'][:,0]))
    out['flags']={k:m.sum(0).tolist()for k,m in flags.items()}
    out['correct']={k:dict(rare=(ans[ind].argmax(-1)==rare[:,None,None,None]).sum(0).tolist(),major=(ans[ind].argmax(-1)==major[:,None,None,None]).sum(0).tolist())for k,ind in [('E',pe),('C',pc)]}
    out['votes']=dict()
    pool=defaultdict(Counter);ids={x['id']for x in plants}
    for x in r:
        if x['id']not in ids:pool[x['genus']][x['gold']]+=1
    hh=np.full(N,-1)
    for i,g in enumerate(gen):
        if pool[g] and sum(pool[g].values())>=3:
            col,total=pool[g].most_common(1)[0]
            if total*2>sum(pool[g].values()):hh[i]=col
    labels=np.load(D/'baseline.npz')['top'][:,:,:,0]
    for k,m in dict(all=hh>=0,nonwhite=(hh>=0)&(hh!=9),white=hh==9,exceptions=(hh>=0)&(hh!=gold),otherExceptions=(hh>=0)&(hh!=gold)&(hh!=9)).items():
        out['votes'][k]=[int(m.sum()),len(set(gen[m])),int((hh[m]==gold[m]).sum()),int((gold[m]==9).sum())]+[(labels[m]==x).sum(0).tolist() for x in (hh[m,None,None],9,gold[m,None,None])]
    ch='黑蓝棕灰绿橙粉紫红白黄'
    with (D/'pairs.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(['pair','family','genus','target','control','exception','majority','form','frame','arm','topE','topC','mE','mC','delta',*groups])
        for i,j,k,t in itertools.product(range(n),range(2),range(2),range(11)):
            w.writerow([i,fp[i],ge[i],plants[pe[i]]['names'][j],plants[pc[i]]['names'][j],ch[rare[i]],ch[major[i]],j,k,arms[t],ch[ans[pe[i],j,k,t].argmax()],ch[ans[pc[i],j,k,t].argmax()],a[i,j,k,t],b0[i,j,k,t],delta[i,j,k,t],*[int(m[i])for m in groups.values()]])
    np.savez(D/'effects.npz',mE=a,mC=b0,delta=delta,rare=rare,major=major,pe=pe,pc=pc)
    save(D/'results.json',out)
    print(out['topAgree'],out['holm'],out['flags'],out['votes'])
    for k in effects['E']:
        print(k,*[round(out[g][k]['latin']['value'],4) for g in effects],np.round(out['delta'][k]['latin']['ci'],3))
if __name__=='__main__':edge()
