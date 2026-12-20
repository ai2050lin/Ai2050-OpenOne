"""Freeze all pairs without using behavior."""
import re,itertools
import p4524_base
from p4534_base import *
def material34(q,log):
    m=panel28(M33);z=sites31();docs=docs31();r=readcsv16(M31);n=len(r);gen=m['gen'];dev=z['train']
    U=np.concatenate([m['u'][[0,2]],m['bg']],axis=1).transpose(1,0,2)
    need(U.shape==(1931,2,2)and np.array_equal(z['ids'][U],np.broadcast_to(np.arange(n)[:,None,None],U.shape)),'identity')
    hues=list(inv.HUES);gold=np.array([hues.index(t['color'])for t in r]);need(len(hues)==11,'palette')
    tok=lambda x:set(docs[x]['ids'][docs[x]['start']:docs[x]['pos'][0]+1])
    strong={t['code']:t['strong']=='True' and t['safe']=='True'for t in meta28()}
    strong.update({t['code']:t['strong']=='True'for t in bundle27('train')['a']})
    need(len(strong)==1931,'lexicon')
    strong=np.array([strong[t['code']]for t in r])
    names=np.array([[docs[x]['name']for x in u[:,0]]for u in U]);tf=templates25()
    uh=set(hues)|set('grey gray violet lilac scarlet golden crimson magenta ivory azure indigo maroon mauve silver'.split())
    latin=('alba','albi','albo','albu','flav','lute','aure','purpur','violac','caerul','coerul','rubr','rose','nigr','atropurp','virid','coccin','ochrol','cyane','pallid','leuc','xanth','chlor','erythr','melan','albid','aurant','fulv')
    cue=[];possible=[];s=[]
    for t,u in enumerate(U):
        x,y=names[t];need(x==r[t]['taxon'] and x!=y,'names')
        for h,k in enumerate(u.ravel()):
            d=docs[k];need(d['name']==names[t,h//2]and d['code']==r[t]['code']and d['text']==tf[h%2]['text'].replace(tf[h%2]['taxon'],d['name']) and 'flower' in d['text'],'question')
        w=re.findall(r'[a-z]+',(x+' '+y).lower());cue.append(any(v in uh for v in w))
        possible.append(any(v.startswith(latin)or any(c in v for c in uh) for v in w))
        s.append((tok(u[0,0]),tok(u[1,0])))
    cue=np.array(cue);possible=np.array(possible)
    groups={}
    for t,k in enumerate(gen):groups.setdefault(k,[]).append(t)
    pair=np.array([p for group in groups.values()for p in itertools.combinations(group,2)])
    i,j=pair.T;need((dev[i]==dev[j]).all()and not set(gen[dev])&set(gen[~dev]),'partition')
    c=gold[i];d=gold[j];diff=c!=d
    d=np.where(diff,d,np.where(c==hues.index('white'),hues.index('yellow'),hues.index('white')))
    clean=np.array([not (s[x][0]|s[y][0])&(s[x][1]|s[y][1])for x,y in pair])
    ok=~(cue[i]|cue[j]);strict=ok&clean&~(possible[i]|possible[j]);hi=strong[i]&strong[j]
    eval0=~dev[i];primary=eval0&ok&clean&diff
    masks=dict(dev=dev[i]&ok&diff,all=eval0&diff,plain=eval0&diff&ok,primary=primary,strong=primary&hi,
          strict=eval0&strict&diff,shared=eval0&ok&~clean&diff,same=eval0&ok&clean&~diff,
          sameAll=eval0&ok&~diff,devClean=dev[i]&ok&clean&diff)
    family=np.array([v['family']for v in r]);rows=[];cases=[]
    for h,(a,b)in enumerate(pair):
        cases.append(dict(left=r[a]['code'],right=r[b]['code'],family=family[a],genus=r[a]['genus'],leftName=names[a,0],rightName=names[b,0],
            leftAlias=names[a,1],rightAlias=names[b,1],c=hues[c[h]],d=hues[d[h]],diff=bool(diff[h]),eval=bool(eval0[h]),
            clean=bool(clean[h]),cue=not bool(ok[h]),possible=bool(possible[a]or possible[b]),strong=bool(hi[h]),primary=bool(primary[h])))
    for name,mask in masks.items():
        rows.append(dict(scope=name,pairs=int(mask.sum()),species=len(set(pair[mask].ravel())),genera=len(set(gen[i[mask]])),families=len(set(family[i[mask]]))))
    log('pairs',len(pair),len(pair))
    archive20(M34,U=U,gen=gen,dev=dev,family=family,gold=gold,names=names,pair=pair,c=c,d=d,clean=clean,cue=cue,
        possible=possible,strongFlag=strong,eligible=dev&~cue,**{'scope_'+k:v for k,v in masks.items()})
    return dict(hues=hues,scopes=list(masks),inputs=int(U.size),source=file_sha(M31/'local/questions.json'),cue=int(cue.sum()),
         possible=int(possible.sum()),pairs=digest(cases),limit='Catalog colors are reference labels. Name flags conservative, not exhaustive. Same-color d is a comparison color only. The two alias sources include common names and alternate scientific names. No stage or cultivar change supplied.'),cases,rows
if __name__=='__main__':stage34(M34,material34,SPEC34['freeze'])
