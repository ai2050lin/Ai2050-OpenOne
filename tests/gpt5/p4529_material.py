"""Tie the three registers and label provenance to the exact existing English prompts."""
import p4524_base
from p4529_base import *
def build29(q,log):
    a,z,ix,_,_,_,test=data21();old=panel28(Y28);u=panel28(U28)
    picked=readcsv16(MIX24);members=meta28()
    idx={v['taxon']:j for j,v in enumerate(a['a'])}
    pool=[(v['j'],v['name'])for v in a['alt'] if v['kind']=='syn' and v['j'] in test]
    main=[(idx[v['taxon']],v['alias']) for v in picked]
    more=[x for x in pool if x not in main];L=main+more;n=len(L)
    need(n==242 and len(main)==164 and len(set(L))==n and set(L)==set(pool),'pool')
    who=np.array([test.index(j)+1323 for j,_ in L])
    need(np.array_equal(who[:164],old['who'])and set(who)==set(who[:164]),'subjects')
    slots=np.array([[[a['ids'][s,h]for h in (2,4)]for s in [a['a'][j]['taxon'],x,a['a'][j]['common']]]for j,x in L])
    need(np.array_equal(slots[:164,1],panel28(U26)['third'].reshape(164,2)),'alignment')
    srcs=a['idx'][slots];templates=templates25()
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    prefix=set();texts=set();calls=[];names=[]
    for k,(j,hist)in enumerate(L):
        item=a['a'][j];r=members[who[k]]
        seq=[item['taxon'],hist,item['common']]
        need(r['taxon']==seq[0] and r['alias']==seq[2] and r['code']==item['code']and r['color']==inv.HUES[item['gold']],'metadata')
        names.append(seq)
        for b,name in enumerate(seq):
            for o,t in enumerate(templates):
                s=t['text'].replace(t['taxon'],name);en=tok.encode(s,add_special_tokens=False)
                j0=s.index('Plant name:\n')+len('Plant name:\n');j1=s.index('Plant part:\n')+len('Plant part:\n')
                need((j0<j1)==(o==0) and s[j0:j0+len(name)]==name and s[j1:j1+6]=='flower','visible')
                if o:prefix.add(s[:j1+6])
                texts.add(s);calls.append((int(slots[k,b,o]),digest([s,en.ids])))
    need(len(prefix)==1 and len(set(calls))==len(texts)==len(np.unique(slots)),'prompt mapping')
    log('source and prefixes',1,3)
    obs=slice26(a,slots.ravel()).reshape(n,3,2,-1)
    need(np.array_equal(obs,z[slots]),'replay')
    top=winner15(obs,q);gold=np.array([a['a'][j]['gold']for j,_ in L])
    six=(top==gold[:,None,None]).all((1,2))
    need(np.array_equal(top[:164,1],u['after'])and np.array_equal(top[:164,[0,2]],u['before'])and np.array_equal(six[:164],old['six']),'behavior')
    log('behavior',2,3)
    cases=[];stats=[]
    for k,i in enumerate(who):
        r=members[i];x,y,v=names[k]
        ts=[tok.encode(s,add_special_tokens=False).ids for s in names[k]]
        cases.append(dict(code=r['code'],taxon=x,historical=y,common=v,genus=r['genus'],family=r['family'],color=r['color'],
           strong=r['strong'],source=r['source'],main=k<164,six=bool(six[k]),lastShared=ts[0][-1]==ts[1][-1],
           epithet=x.split()[-1].lower()==y.split()[-1].lower(),disjoint=not bool(set(ts[1])&set(ts[0]+ts[2])),
           anyCommon=bool((set(ts[0])|set(ts[1]))&set(ts[2])),nCurrent=len(ts[0]),nHistoric=len(ts[1]),nCommon=len(ts[2]),
           currentAnswers=names16(top[k,0]),historicAnswers=names16(top[k,1]),commonAnswers=names16(top[k,2])))
    yes=top==gold[:,None,None]
    for name,mask in groups29(dict(six=six)).items():
        stats.append(dict(scope=name,**report29(cases,mask),allRight=int(six[mask].sum()),correct=int(yes[mask].sum()),
            disjoint=sum(x['disjoint']for j,x in enumerate(cases)if mask[j]),
            colorCount=len(set(gold[mask])),sameSix=int((top[mask]==top[mask,0,0,None,None]).all((1,2)).sum()),
            noClass=int((top[mask]<0).sum())))
    archive20(M29,who=who,slots=slots,origin=srcs,top=top,six=six,gold=gold,obs=obs)
    log('material',3,3)
    return dict(owners=len(set(who)),observations=len(texts),triples=n,inputs=digest(sorted(set(calls))),
        sources={str(i):int((srcs[...,0]==i).sum())for i in range(4)},
        limit='Registered name order current, historic, common. Two English forms per name (2 NP and 4 PN). Original questions accessed by logical row and checked against cached scores. Aliases of the same subject are not independent.'),cases,stats
if __name__=='__main__':
    stage29(M29,build29,SPEC29['scope'])
