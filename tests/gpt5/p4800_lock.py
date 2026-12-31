from p4800_panel import *
import random,itertools
def style(x):
    t=x['lead'].strip()
    return (x['lead'].startswith(' '),t[:1].isupper(),len(x['tokens']))
def margin(x):return x['logit'][0]-x['rival'][0][1]
def choose(d,b):
    ok={i for i,x in enumerate(b) if eligible(x) and parse(x['lead'],'')[0]==[x['label']]}
    paired={i for i in ok if i^1 in ok and len(d['seq'][i])==len(d['seq'][i^1]) and d['spans'][i]==d['spans'][i^1] and d['seq'][i][:d['spans'][i][-1]+1]==d['seq'][i^1][:d['spans'][i][-1]+1]}
    prevb=checked('base');verified={(x['name'],x['slot'],x['label'])for x in prevb if eligible(x)}
    def stable(i):
        a=b[i]
        return (a['name'],a['slot'],a['label'])in verified or any(a['name']==b[j]['name']and a['slot']==b[j]['slot']and i!=j and a['label']==b[j]['label']for j in ok)
    stable_ids={i for i in ok if stable(i)}
    rng=random.Random(4800);out=[];missing=[]
    for i in sorted(paired):
        a=b[i];r=b[i^1];labs={a['label'],r['label']};L=len(d['seq'][i]);span=d['spans'][i]
        def cost(k):
            u=b[k]
            return (int(u['excluded']),int(d['spans'][k]!=span or len(d['seq'][k])!=L),int(k not in stable_ids),style(a)!=style(u),abs(margin(u)-margin(a)),k)
        pool=sorted([j for j in ok if b[j]['kind']=='fruit'and b[j]['form']==a['form']and b[j]['slot']==a['slot'] and b[j]['name']!=a['name'] and b[j]['family']!=a['family']and b[j]['entity']!=a['entity']],key=cost)
        same=[k for k in pool if b[k]['label']==a['label']]
        other=[k for k in pool if b[k]['label']not in labs]
        # Minimize total violations lexicographically. No intervention data used.
        candidates=[]
        for u,v in itertools.combinations(other,2):
            if b[u]['family']==b[v]['family']or b[u]['label']==b[v]['label']:continue
            h=next((k for k in same if b[k]['family']not in (b[u]['family'],b[v]['family'])),None)
            if h is None:continue
            cu,cv,ch=map(cost,[u,v,h])
            m=abs(margin(b[u])-margin(b[v]))
            candidates.append(((cu[0]+cv[0],cu[1]+cv[1],ch[0],ch[1],cu[2]+cv[2],cu[3]+cv[3],ch[2],ch[3],m+cu[4]+cv[4]+ch[4]),u,v,h))
        if not candidates:missing.append(i);continue
        score,x,y,h=min(candidates)
        if rng.random()<.5:x,y=y,x
        exact=sum(score[:4])==0
        cat='control'if a['kind']=='control'else 'legacy'if a['excluded']else 'samePartColor'if len(labs)==1 else 'otherFruit'
        steady=i in stable_ids and (i^1) in stable_ids
        strict=exact and steady and sum(score[4:8])==0 and max(abs(margin(a)-margin(b[k]))for k in (x,y,h))<=1
        out.append(dict(seq=i,A=x,B=y,S=h,category=cat,stable=steady,exact=exact,strict=strict,new=a['new'],family=a['family'],entity=a['entity'],slot=a['slot'],name=a['name'],color=a['label'],opposite=r['label'],targetA=b[x]['label'],targetB=b[y]['label'],margin=margin(a),gap=score[-1],
            prediction='loss'if margin(a)<.4 else 'held',hypothesis='A follows A; B follows B; H6 stronger than H22; restore both returns original; S protected'))
    sel=[]
    for cat,cap in [('otherFruit',150),('control',36),('samePartColor',32),('legacy',34)]:
        opts=sorted([x for x in out if x['category']==cat],key=lambda x:(not x['new'],not x['strict'],not x['exact'],not x['stable'],x['gap'],x['seq']))
        used=set();chosen=[]
        for keys in [('family',),('entity',),('entity','slot'),('name','slot')]:
            uniq={tuple(r[k] for k in keys)for r in chosen}
            for r in opts:
                key=tuple(r[k]for k in keys)
                if r['seq'] in used or key in uniq or len(chosen)>=cap:continue
                uniq.add(key);used.add(r['seq']);chosen.append(r)
        sel.extend(chosen)
    return dict(eligible=sorted(ok),paired=sorted(paired),missing=missing,pool=out,receivers=sel)
def main():
    verify(R/'seal.json');d=read(R/'panel.json');b=stage_rows('base');pick=choose(d,b)
    for k,v in pick.items():print(k,len(v))
    for k in ('otherFruit','control','samePartColor','legacy'):
        a=[x for x in pick['receivers']if x['category']==k]
        print(k,len(a),'families',len(set(x['family']for x in a)),'exact stable strict new',*[sum(y[z]for y in a)for z in ('exact','stable','strict','new')])
    if 'lock'in sys.argv:
        assert not (R/'lock.json').exists()
        write(R/'test.json',dict(**d,**pick))
        write(R/'lock.json',links([R/'seal.json',R/'test.json',R/'cross.md',R/'base/done.json',src/'p4800_lock.py',src/'p4800_run.py']))
if __name__=='__main__':main()
