"""Crossed names x prompts, retaining negative cross-products. No search over layers."""
from p4521_base import *
def parts21(x):
    # shape pairs by 2 names by 5 prompts by C channels
    p=x.shape[2];a=x[:,0];b=x[:,1]
    sq=(x*x).mean((1,2,3))
    same=((x.sum(2)**2).mean((1,2))-sq*p)/(p*(p-1))
    direct=(a*b).mean((1,2))
    cross=((a.sum(1)*b.sum(1)).mean(1)-p*direct)/(p*(p-1))
    return np.stack([sq,same,cross,direct],1)
def rates21(m,pairs,stats,meta):
    D,num=dist21(m,pairs,stats)
    r=dict(**meta,**num)
    for k,v in [('energy',D[:,0]),('repeat',D[:,1]),('shared',D[:,2]),('nameResidual',D[:,1]-D[:,2]),('promptRemainder',D[:,0]-D[:,1]),('samePrompt',D[:,3])]:
        ci21(r,k,v if k=='energy'else v/D[:,0])
    return r
def shuffle21(x,m,te):
    # Permute common-name identities (whole five-frame blocks) within each genus.
    rng=np.random.default_rng(4521);values=[];fam=[]
    for (family,_),ix in bygen17(m,te):
        a,b=x[ix].transpose(1,0,2,3);n=len(ix);p=x.shape[2];c=x.shape[-1]
        H=(a.sum(1)@b.sum(1).T-a.reshape(n,-1)@b.reshape(n,-1).T)/(c*p*(p-1))
        perm=np.vstack([np.arange(n),rng.random((4096,n)).argsort(1)])
        cross=2*(H[np.arange(n),perm].sum(1)-H.sum()/n)/(n-1)
        values.append(cross);fam.append(family)
    val=np.stack(values);avg=val.mean(0)
    same=np.mean([np.mean(x[ix]**2) for _,ix in bygen17(m,te)])
    drop={f:float(np.mean(val[np.array(fam)!=f,0]))for f in sorted(set(fam))}
    return dict(observed=float(avg[0]),nullMean=float(avg[1:].mean()),p=float((1+(avg[1:]>=avg[0]).sum())/len(avg)),
        null95=np.quantile(avg[1:],[.025,.975]).tolist(),leaveFamilyOut=drop,rawMeanSquare=float(same))
def views21(q,log):
    m,z,f,p,h,tr,te=data21();a=m['a'];y=m['y']
    x=zero16(z[f,:11].astype(float));w=winner15(z[f],q)
    ok=(w==y[:,None,None]).all((1,2))
    strict=np.array([v['strict'] for v in a])
    pairs=pairing21(m,te);i,j=pairs.T
    def tokens(k):
        r=p[k];return {r['ids'][t]for t in r['spans']['N']}
    shared=np.array([any(tokens(u)&tokens(v)for u,v in zip(aa,bb))for aa,bb in h])
    def grams(s):
        s='.'+s.lower()+'.';return {s[k:k+n] for n in [2,3]for k in range(len(s)-n+1)}
    def char(v):
        s=grams(v['taxon']);t=grams(v['common']);return len(s&t)/np.sqrt(len(s)*len(t))
    ch=np.array([char(v)for v in a]);cut=float(np.median(ch[tr]))
    lens=np.array([len(r['spans']['N']) for r in p])[h]
    no=~(shared[i]|shared[j]);diff=y[i]!=y[j]
    masks=dict(all=np.ones(len(i),bool),same=~diff,different=diff,strict=strict[i]&strict[j],noOverlap=no,
        lowChars=(ch[i]<=cut)&(ch[j]<=cut),equalLength=(lens[i]==lens[j]).all((1,2)),
        distinctNoOverlap=diff&no,stable=ok[i]&ok[j],strictStable=ok[i]&ok[j]&strict[i]&strict[j])
    cases=[];rows=[];shuffles={};parts={}
    for label,select in [('all11',np.arange(11)),('noWhiteYellow',np.arange(9))]:
        need(q['design']['colors'][-2:]==['white','yellow'],'white yellow')
        block=zero16(x[:,:,:,select]);s=parts21(block[i]-block[j]);parts[label]=s
        for scope,mask in masks.items():
            if mask.any():rows.append(rates21(m,pairs[mask],s[mask],dict(channel=label,scope=scope)))
        comp=shuffle21(block,m,te);shuffles[label]=comp
        expected=next(r for r in rows if r['scope']=='all'and r['channel']==label)
        need(abs(comp['observed']-expected['energy']*expected['shared'])<1.e-8,'shuffle cross-check')
        log(label,len(parts),3)
    r=np.arange(len(pairs));D=x[i]-x[j];orient=D[r,:,:,y[i]]-D[r,:,:,y[j]]
    for n,(u,v)in enumerate(pairs):
        sq,rep,com,cur=parts['all11'][n]
        cases.append(dict(family=a[u]['family'],genus=a[u]['genus'],A=a[u]['taxon'],B=a[v]['taxon'],colorA=inv.HUES[y[u]],colorB=inv.HUES[y[v]],charA=ch[u],charB=ch[v],
            energy=sq,repeated=rep,common=com,samePrompt=cur,**{k:bool(b[n])for k,b in masks.items()if k!='all'},
            tenAligned=bool((orient[n]>0).all())if diff[n]else '',tenAgainst=bool((orient[n]<0).all())if diff[n]else ''))
    need(len(i)==2110 and (masks['stable']&~diff).sum()==114 and (masks['strictStable']&~diff).sum()==22,'cohort')
    archive20(V21,pairs=pairs,x=x,strict=strict,char=ch,shared=shared,lens=lens,ok=ok,orient=orient,**parts)
    return dict(null=shuffles,cut=cut,n=2110,diff=int(diff.sum()),order=['energy','repeat','shared','samePrompt'],
        limit='Moment accounting. No identification of independent latent variables. Form and name effects may interact. Small subsets and behavior-conditioned masks descriptive.'),cases,rows
if __name__=='__main__':
    stage21(V21,views21,'Split pair energy into same-name disjoint-frame cross product, different-name disjoint-frame cross product and residuals. All 20 ordered distinct frame combinations per pair. Repeat excluding white/yellow and recenter. Permute common identities as intact blocks within genus 4096 times incl possible fixed points. Upper tail one-sided. Require agreement with trace identity. Equal-weight genus ratios of global sums. Both names low 2/3-gram cosine relative to discovery median, no overlapping name token ID, equal token lengths in both naming systems, strict sources, same/different colors and post hoc correct pairs. Preserve negative shares.')
