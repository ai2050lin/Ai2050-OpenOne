"""Label policy frozen before old-output rescoring. Exact named lists, inter-table agreement and explicit ignorance."""
import p4524_base
from p4537_base import *
import re
LABEL37=dict(main=SPEC37['reference'],
 policy='Keep P4535 labels. Parse only exact basic terms and comma lists, or multiple basic fields under one table. KO columns never provide multiple colors from unknown counts. Exclude ambiguous composite NCSU codes from literal tier, keep separately as mapped. NHNSW grouped colors, suffixes, synonyms, parts and WordNet are diagnostics only. A finite candidate set requires same set per table, no undefined values, one or two colors maximum and majority per counted field. Multiple differing KO modes alone are conflict, never a list. Stable two-table also vetoes disagreement at any available synonym/component. No reference here implies independent occurrences, cultivar or typicality.',
 panels='For old-model feasibility, keep the original and union with direct list candidates, all reported basic labels, and additional hints separately. Any such union is only an upper diagnostic, never overwrite the old factual label.')
def parse37(s):
    parts=[x.strip()for x in s.split(',')]
    return sum(bit37(x)for x in set(parts))if all(x in inv.HUES for x in parts)else 0
def hints37(s):
    return sum(bit37(x)for x in set(re.findall(r'[a-z]+',s)))
def labels37(q,log):
    ref=readcsv16(U35);old={r['code']:r for r in readcsv16(M31)}
    dictionary={v['code']:bit37(v['direct'])for v in readcsv16(W36)if v['one']=='True'and v['direct']}
    nonmissing=lambda v:v.strip().lower() not in ('','na','-','none','null','nan')
    comments=set()
    for path in roster16mod.extra:
        if path.parent.name=='eFLOWER_Dun_2022':
            for line,v in parse35(path):
                if nonmissing(v['Notes']):comments.add(line)
    raw=readcsv16(A37)
    context={s:len({r['code']for r in raw if r[s]=='True' and (s!='comment' or (r['source']=='eFLOWER_Dun_2022'and int(r['line'])in comments))})for s in ['region','bloom','comment']}
    log('qualifiers',1,2)
    cases=[];rows=[]
    for r in ref:
        code=r['code'];ev=json.loads(r['evidence']);by=defaultdict(int);unknown=False;ambig=False
        maj=True;allBasic=loose=tail=parts=syn=0
        for tab,line,key,val,a,b in ev:
            v=parse37(val);ambig|=tab=='NCSU'and '/'in key
            unknown|=not v;by[tab]|=v;allBasic|=v;loose|=hints37(val)
            maj&=bool(not b or 2*a>b);tail+=b-a
        for line,key,val in json.loads(r['components']):parts|=hints37(val)
        for ve in json.loads(r['synonyms']).values():
            for tab,line,key,val,a,b in ve:syn|=hints37(val)
        sets=set(by.values());disagree=len(sets)>1 or by.get('KO',0).bit_count()>1
        mapped=allBasic if not(unknown or disagree)and maj and 1<=allBasic.bit_count()<=2 else 0
        explicit=mapped if not ambig else 0
        veto=any(not parse37(v)or parse37(v)&~explicit for _,_,v in json.loads(r['components']))
        veto|=any(not parse37(v)or parse37(v)&~explicit or b and 2*a<=b for ve in json.loads(r['synonyms']).values()for _,_,_,v,a,b in ve)
        two=explicit if len(by)>=2 and not veto else 0
        name=old.get(code);in34=bool(name and name['taxon']==r['taxon'])
        gold=bit37(name['color'])if in34 else 0
        lexical=dictionary.get(code,0)
        cases.append(dict(code=code,taxon=r['taxon'],genus=r['genus'],family=r['family'],in34=in34,allowed=allowed36(r),gold=gold,
            original=bit37(r['color'])if r['ok']=='True'else 0,prior=bit37(r['color'])if r['conservative']=='True'else 0,
            nTables=len(by),tables=pack37(by),unknown=unknown,ambiguous=ambig,disagree=disagree,majority=maj,tail=tail,
            direct=allBasic,explicit=explicit,two=two,mapped=mapped,reported=hues37(explicit),broad=loose,syn=syn,part=parts,gloss=lexical,
            hints=loose|syn|parts|lexical,uncounted=bool(tail),jointTables=len(by)>1 and not disagree and not unknown))
    families={w['family']for w in old.values()}
    for scope,group in [('catalog',cases),('old',[v for v in cases if v['in34']]),('outside',[v for v in cases if v['family']not in families])]:
        for name in ['original','prior','explicit','two','mapped','direct','broad','hints']:
            subset=[v for v in group if v[name]]
            rows.append(dict(scope=scope,rule=name,total=len(group),nonempty=len(subset),single=sum(v[name].bit_count()==1 for v in subset),
                pair=sum(v[name].bit_count()==2 for v in subset),multiple=sum(v[name].bit_count()>2 for v in subset),
                addToOld=sum(bool(v['gold']and v[name]&~v['gold'])for v in subset),
                changes=sum(bool(v['gold']and not v['gold']&v[name])for v in subset),
                genera=len({(v['family'],v['genus'])for v in subset}),families=len({v['family']for v in subset})))
    counts={k:sum(bool(v[k])for v in cases)for k in ['unknown','ambiguous','disagree','uncounted','in34','prior','original']}
    need(counts['prior']==528 and counts['original']==7155,'prior material')
    log('derive',2,2)
    return dict(rule=LABEL37,counts=counts,context=context,oldAbsent=len(old)-counts['in34'],notes='Filter NA placeholders from raw metadata. Tail means any counted mode not unanimous. No identified alternative hue from that count alone.'),cases,rows
if __name__=='__main__':stage37(L37,labels37,LABEL37,[A37],['p4537_evidence.py','p4536_lexicon.py'])
