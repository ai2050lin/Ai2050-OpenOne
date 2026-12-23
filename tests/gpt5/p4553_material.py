"""Derive three-name flower examples without model outcomes."""
from p4553_base import *
from p4549_material import tri,choose
import p4516_roster as lib
import re
from collections import Counter
def assemble():
    plan,questions,pool=meta();tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    mat=lib.inv.mat
    require(SOURCE==mat.USDA and list(map(sha,lib.raws))==lib.hashes,'source archives')
    def tokens(x):return tok.encode(x,add_special_tokens=False).ids
    known=defaultdict(set);syn=defaultdict(list);base={}
    norm=mat.canon
    subjects={questions[int(u[0,0])]['code']:i for i,u in enumerate(pool['U'])}
    with SOURCE.open(encoding='cp1252',errors='replace',newline='')as f:
        for line,t in enumerate(csv.DictReader(f),2):
            code=t['Symbol'];raw=t['Scientific Name with Author'];a=mat.binomial(raw);c=t['Common Name']
            for s in (a,c):
                if s:known[norm(s)].add(code)
            if code not in subjects or not a:continue
            if not t['Synonym Symbol']:base[code]=(a,c,line)
            elif not re.search(r'\b(ssp|var|subsp|forma|f)\.',raw):syn[code].append((a,line,t['Synonym Symbol']))
    for path in lib.inv.nc.FILES:
        with lib.zipfile.ZipFile(path)as z:
            for name in z.namelist():
                x=json.loads(z.read(name))
                for a in x.get('aliases',[]):known[norm(a)].add(x['taxon'])
    old={r['code']for r in read(SRC52/'three/local/roster.json')['all']for r in [dict(code=k)for k in r['code']]}
    seen={v['family']for v in cases()['dev']['items']}
    heard={v['family']for v in bench()['items']}
    bank={};totals=Counter()
    for code,idx in subjects.items():
        if code not in base:continue
        sc,cm,ln=base[code];g=str(pool['gen'][idx]);family=str(pool['family'][idx])
        if [sc,cm]!=pool['names'][idx].tolist() or not cm or cm!=cm.strip():continue
        if pool['cue'][idx]or mat.cue(cm,sc):continue
        totals['common']+=1
        if known[norm(cm)]!={code}or known[norm(sc)]!={code}:continue
        A,C=map(tokens,[sc,cm])
        if len(C)<2 or len(C)>14 or set(C)&set(A):continue
        best=[]
        for h,l,sy in syn[code]:
            if h==sc or known[norm(h)]!={code} or mat.cue('',h) or re.search('candida|cardinalis|indigo|a[u]?rantia|punice|sanguine|caesi|citrin|croce|carmine|ochroleuc|cerule|azure|maculat',h.lower()):continue
            H=tokens(h)
            if set(H)&set(C)or len(H)>15:continue
            same=sc.split()[-1]==h.split()[-1]
            best.append((same,len(tri(h)&tri(sc)),len(set(H)&set(A)),abs(len(A)-len(H)),h,l,sy,H))
        if not best:continue
        same,_,_,_,h,l,sy,H=min(best)
        bank[idx]=dict(id=idx,code=code,names=[sc,h,cm],tokens=[A,H,C],family=family,genus=g,old=code in old,
            line=ln,history=l,symbol=sy,retained=same,dev=bool(pool['dev'][idx]),priorDev=family in seen,priorMain=family in heard,
            gold=int(pool['gold'][idx]))
    options=[]
    for i,j in pool['pair']:
        if i not in bank or j not in bank:continue
        a,b=bank[i],bank[j]
        if a['genus']!=b['genus']or a['family']!=b['family']:continue
        t=[[a['tokens'][k],b['tokens'][k]]for k in range(3)]
        if any(x==y for x,y in t):continue
        A,H,C=[set(x+y)for x,y in t]
        if C&(A|H):continue
        chars=[tri(a['names'][k])|tri(b['names'][k])for k in range(3)]
        lens=[len(x)+len(y)for x,y in t]
        options.append(dict(subj=[int(i),int(j)],code=[a['code'],b['code']],names=[a['names'],b['names']],gold=[a['gold'],b['gold']],
           family=a['family'],genus=a['genus'],same=a['gold']==b['gold'],dev=a['dev'],priorDev=a['priorDev'],priorMain=a['priorMain'],
           changed=not (a['retained']or b['retained']),neither=not (a['old']or b['old']),allClear=not bool(A&H),
           plain=not bool(chars[2]&(chars[0]|chars[1])),matchList=lens[0]==lens[1],matchCue=len(t[2][0])==len(t[2][1])))
    print('source',totals,len(bank),'changed',sum(not r['retained']for r in bank.values()))
    sets=[]
    for dev in [False,True]:
        for change in [True,False]:
            subset=[v for v in options if v['dev']==dev and v['changed']==change]
            rec=dict(dev=dev,changed=change,**meta49(subset),**{k:sum(v[k]for v in subset) for k in ['plain','neither','matchList','matchCue','allClear','same','priorDev','priorMain']})
            print(rec);sets.append(rec)
    return dict(bank=list(bank.values()),options=options,counts=sets)
def run(d,store):
    x=assemble()
    if store:save(d/'roster.json',x)
    else:require(read(d/'roster.json')==x,'same roster')
if __name__=='__main__':
    spec=dict(SPEC53,material='All 1931 P4531 owner codes in P4534 with a matching USDA accepted name and real common name. Unique aliases, P4516 archive checks + cue screens. Prefer changed epithet, least overlap, most similar length. Require common token set disjoint from both whole candidate list spans, same genus by accepted name. No behavior selection. Report new vs head development families separately. Exclude externally held species by construction of P4531.',archives=lib.hashes)
    calc(protocol('material',spec,['material']),run)
