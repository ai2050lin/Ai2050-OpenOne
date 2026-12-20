"""Create the three-species contrasts from archived prompt identities without opening scores."""
import p4524_base
from p4536_lexicon import *
def panel36(q,log):
    m=panel28(M34);r=readcsv16(M31);docs=docs31();n=len(r);gold=m['gold'];hues=list(inv.HUES)
    src={v['code']:v for v in readcsv16(U35)}
    g=m['gen'];f=m['family'];dev=m['dev']
    good=~m['cue']&np.array([allowed36(v)for v in r])
    need(len(r)==1931 and not set(f[dev])&set(f[~dev]),'family')
    groups=defaultdict(set)
    for i,j in m['pair'][m['clean']]:
        if good[i]and good[j]:
            need(g[i]==g[j]and f[i]==f[j],'genus')
            groups[i].add(j);groups[j].add(i)
    def flag(v,k):
        t=src.get(v['code'])
        return bool(t and t['color']==v['color']and t['taxon']==v['taxon']and t['ok']=='True' and t[k]=='True'
                    and t['altConflict']=='False'and t['partConflict']=='False')
    strong=np.array([flag(v,'strong')for v in r]);strict=np.array([flag(v,'conservative')for v in r])
    sets=[];lengths=[];spell=[]
    for t,u in enumerate(m['U']):
        v=[docs[j]for j in u[:,0]]
        need(all(x['code']==r[t]['code']and x['text'].endswith('The color is "')for x in v),'inputs')
        sets.append([set(x['ids'][x['start']:x['pos'][0]+1])for x in v])
        lengths.append([x['pos'][0]+1-x['start']for x in v])
        spell.append([set(grams24(x['name'].lower()))for x in v])
    def sim(i,j):
        a,b=spell[i][0],spell[j][1];return len(a&b)/np.sqrt(len(a)*len(b))
    triples=[];lex=[];sizes=np.array(lengths);log('names',1,2)
    for i in sorted(groups):
        for j in sorted(groups[i]):
            if i>=j or gold[i]!=gold[j]:continue
            x=sim(i,i)+sim(j,j)-sim(i,j)-sim(j,i)
            for k in sorted(groups[i]&groups[j]):
                if gold[k]==gold[i]:continue
                need(not (sets[i][0]|sets[j][0]|sets[k][0])&(sets[i][1]|sets[j][1]|sets[k][1]),'disjoint')
                need(all(len({m['names'][t,v]for t in (i,j,k)})==3 for v in [0,1]),'duplicates')
                triples.append((i,j,k));lex.append(x)
    a=np.asarray(triples);i,j,k=a.T;c=gold[i];d=gold[k];te=~dev[i];lex=np.array(lex)
    need((te==~dev[j]).all()and(te==~dev[k]).all()and(c!=d).all()and(c==gold[j]).all(),'identity')
    scopes=dict(primary=te,development=~te,strong=te&strong[a].all(1),conservative=te&strict[a].all(1),
        noHint=te&~m['possible'][a].any(1),matchedLength=te&(sizes[i]==sizes[j]).all(1),
        noLex=te&(lex<=1e-7),noWhiteYellow=te&(c<9)&(d<9))
    rows=[];cases=[]
    for name,mask in scopes.items():
        edges=set(zip(i[mask],j[mask]));tgt=set(zip(i[mask],j[mask],d[mask]))
        rows.append(dict(scope=name,triples=int(mask.sum()),species=len(set(a[mask].ravel())),genera=len(set(g[i[mask]])),
                 families=len(set(f[i[mask]])),AB=len(edges),contrasts=len(tgt)))
    for loc,(l,b,z)in enumerate(a):
        cases.append(dict(A=r[l]['code'],B=r[b]['code'],C=r[z]['code'],family=f[l],genus=r[l]['genus'],c=hues[c[loc]],d=hues[d[loc]],
                     lexical=lex[loc],**{name:bool(val[loc])for name,val in scopes.items()}))
    archive20(M36,triple=a,c=c,d=d,lex=lex,sizes=sizes,good=good,strongItem=strong,conservativeItem=strict,**scopes)
    log('triples',len(a),len(a))
    return dict(scopes=list(scopes),panels=digest(cases),source=check34(M34),grades=check35(U35),rule=SPEC36['panel'],
          limit='Primary = all eligible exposed contrasts including weak labels. noLex: correct cross-name pairing does not beat reversal under character 2/3-grams. Neither lexical matching nor spelling length controls guarantee independence.'),cases,rows
if __name__=='__main__':stage36(M36,panel36,SPEC36['panel'],[],['p4534_pairs.py','p4536_lexicon.py','p4534_features.py'])
