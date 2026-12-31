"""Exploratory, surface evidence for same initial action with distinct explicit objects."""
from p4792_stats import *
lex={
 'measure':{'time':'time|seconds?|duration|intervals?|hours?|minutes?', 'pressure':'pressure','voltage':'voltage|potential difference','angle':'angles?', 'length':'lengths?|distance|dimensions?|height|width|diameter', 'speed':'speed|velocity'},
 'cut':{'wood':'wood|timber|logs?|lumber|trees?', 'metal':'metal|pipes?', 'meat':'meat|bones?', 'bread':'bread|loaves','hair':'hair|wool', 'plants':'branches|hedges?|plants?|shrubs?', 'tissue':'tissue|skin|incisions?', 'food':'vegetables?|fruits?|food'},
 'clean':{'teeth':'teeth|gums?', 'dishes':'dishes|utensils|dishware','surfaces':'windows?|surfaces?|glass|floors?', 'laundry':'laundry|clothes|clothing|garments', 'hands':'hands|body|skin'},
 'transport':{'people':'passengers?|people|persons?|students?|children','sick':'patients?|sick|injured','cargo':'goods|cargo|freight|merchandise|packages?|belongings|furniture'},
 'store':{'books':'books?', 'clothes':'clothes|clothing|garments?', 'files':'files?|documents?|paperwork|papers?', 'liquids':'liquids?|water|beverages?|drinks?', 'food':'food|groceries', 'trash':'waste|trash|garbage'}
}
def detail(v,text):
    return sorted(k for k,p in lex.get(v,{}).items()if re.search(r'\b(?:'+p+r')\b',text.lower()))
def word(y):
    m=re.match(r"\s*([a-z]+)\b",y['response'].lower())
    return m[1]if m else ''
def analyse(tag):
    p=R/tag;d=blocks(p);rows2=[];records=[];ex=[];valid=[];paired=[];identity=[]
    for i,x in d.items():
        r=x['natural'];alt=d[i^1]['natural'];v=r['value']
        if not eligible(r):continue
        if not i%2 and eligible(alt):
            paired.append(dict(i=i,task=r['task'],name=r['name'],value=v,wordA=word(r),wordB=word(alt),different=r['first']!=alt['first'],a=r['response'],b=alt['response'],offA=x['off']['response'],offB=d[i^1]['off']['response']))
        if 'cross'in x:
            q=d[2*rows[r['row']]['cross']+i%2]
            if not r['task'] and eligible(q['natural']):
                identity.append(dict(i=i,form=i%2,name=r['name'],color=r['response'],use=q['natural']['response'],colorOwn=x['off']['response'],useOwn=q['off']['response'],colorCross=x['cross']['response'],useCross=q['cross']['response'],offFlip=int(r['first']!=x['off']['first'])+int(q['natural']['first']!=q['off']['first']),crossFlip=int(r['first']!=x['cross']['first'])+int(q['natural']['first']!=q['cross']['first'])))
        if v not in lex:continue
        obj=detail(v,r['response'])
        if len(obj)!=1 or not word(r) or '?' in r['response']:continue
        row=dict(i=i,form=i%2,name=r['name'],value=v,word=word(r),token=r['first'],detail=obj[0])
        for k in arms[:6]:
            y=x[k];row[k]=y['response']
            row[k+'Held']=y['label']=='keep'and obj[0] in detail(v,y['response'])and '?'not in y['response']
        valid.append(row)
    for f in [0,1]:
        cand=[]
        for x in valid:
            for y in valid:
                if x['form']==f==y['form']and x['i']<y['i']and x['token']==y['token']and x['word']==y['word']and x['value']==y['value']and x['detail']!=y['detail']:
                    cand.append((x,y))
        used=set()
        for x,y in cand:
            ok=not {x['i'],y['i']}&used
            if ok:used.update((x['i'],y['i']))
            records.append(dict(form=f,token=x['token'],word=x['word'],disjoint=ok,a=x['i'],b=y['i'],A=x['name'],B=y['name'],detailA=x['detail'],detailB=y['detail'],rawA=x['natural'],rawB=y['natural'],offA=x['off'],offB=y['off'],holdA=x['offHeld'],holdB=y['offHeld']))
    for name,array in [('detail',valid),('same_word',records),('same_fact',paired),('same_object',identity)]:
        if array:save(p/(name+'.csv'),array)
    for f in (0,1):
        sub=[x for x in records if x['disjoint']and x['form']==f];same=[x for x in identity if x['form']==f]
        info=dict(form=f,pairs=len(sub),held=sum(int(x['holdA'])+int(x['holdB']) for x in sub),
           dual=len(same),dualOff=sum(x['offFlip']for x in same),dualCross=sum(x['crossFlip']for x in same),
           wordByTask={str(k):[sum(x['different']for x in paired if x['task']==k),sum(x['task']==k for x in paired)] for k in (0,2)})
        ex.append(info)
        print(tag,info,[(x['a'],x['b'])for x in sub])
    write(p/'detail.json',ex)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:analyse(tag)
