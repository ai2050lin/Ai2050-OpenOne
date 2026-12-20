"""Are there enough previously unscreened same-color congeneric neighbors for six additional queries?"""
from p4521_base import *
from p4515_facts import panels15,F15
O21=ROOT21/'roster'
def roster21(q,log):
    mat={v['taxon']:v for v in readcsv16(M21)}
    data,qs,_,w,y=panels15(q);ok=(w==y[:,None,None]).all((1,2))
    need(int(ok.sum())==707,'prior four')
    m,z,f,p,h,tr,te=data21()
    look={v['code']:j for j,v in enumerate(m['a'])}
    fam={v['family']for v in m['a']}
    used=set()
    for r in read(OD/'pilot.json'):
        used.add(r['code'])
    cases=[];rows=[];eligible=defaultdict(list)
    for j,v in enumerate(data):
        r=mat[v['taxon']];clean=r['flower']==r['oldFlower']
        need(r['code']==v['code'],'identity')
        prev=look.get(v['code'],-1)
        status='prior'if prev>=0 else 'pilot'if v['code']in used else 'additional'
        passes=bool(v['strict'] and ok[j] and clean and status!='pilot')
        cases.append(dict(taxon=v['taxon'],family=v['family'],genus=v['genus'],common=v['common'],code=v['code'],color=inv.HUES[y[j]],
            status=status,outside56=v['family']not in fam,i=j,prior=prev,clean=clean,strict=v['strict'],fourOK=bool(ok[j]),eligible=passes,selected=False))
        if passes:eligible[v['family'],v['genus'],y[j]].append(j)
    for group,ids in eligible.items():
        if len(ids)>=2:
            for i in ids:cases[i]['selected']=True
    for scope,criterion in [('all',lambda v:True),('additional',lambda v:v['status']=='additional'),('outside56',lambda v:v['outside56']),('prior',lambda v:v['status']=='prior')]:
        for label,use in [('strictFour',lambda v:v['strict']and v['fourOK']),('compatible',lambda v:v['eligible']),('selected',lambda v:v['selected'])]:
            sub=[x for x in cases if criterion(x)and use(x)]
            n=Counter((v['family'],v['genus'],v['color'])for v in sub)
            group={k[:2]for k,v in n.items()if v>=2}
            rows.append(dict(scope=scope,tier=label,n=len(sub),pairs=sum(v*(v-1)//2 for v in n.values()),
                  genera=len(group),families=len({k[0]for k in group}),colors=dict(sorted(Counter(x['color']for x in sub).items()))))
    main=next(r for r in rows if r['scope']=='additional'and r['tier']=='selected')
    log('audited',1,1)
    return dict(gate=main['genera']>=20 and main['families']>=10,additional=main,oldPilot=len(used),limits='Selection conditional on old four answers being correct. Only feasibility of same-color protections. Never independent colors or fresh discovery families.'),cases,rows
if __name__=='__main__':
    stage21(O21,roster21,'Beyond the mixed-color 616, rejoin P4515 four-answer full 2055 screen, strict original flower + no complex or incompatible new label, both plants in genus share one color. Exclude already measured pilot. If >=20 genera and >=10 families of additional same-color pairs, fill only missing frame scores, total at most 1200 questions. No new positives counted for old templates. Use all eligible, no selection by extra scores.',[M21,U21],['p4515_facts.py','p4515_screen.py'],assets=[OD/'pilot.json'])
