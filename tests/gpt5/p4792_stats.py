"""Keep vocabulary matches, full-string rescue and substitutions separate."""
from p4792_audit import *
from scipy.stats import binomtest
def eligible(v):return v['label']=='keep'and v['onset']==0
def same(v,y):return v['stop']!='limit'and y['stop']!='limit'and v['response']==y['response']
def count(a):return dict(collections.Counter(a))
def summary(tag):
    p=R/tag;readR=read(p/'outputs.json');b=blocks(p);stats=[];examples=[];t=np.load(p/'trace.npz')
    comp=t['candidates'];scores=t['scores'];details=[];pairs=[];allv=[]
    for s,x in b.items():
        v=x['natural'];other=b[s^1]['natural']
        ranks=np.searchsorted(comp,[v['first'],readR[v['case']]['rival'][0][0]])
        for k,y in x.items():
            lead=scores[y['case'],ranks];y['margin']=float(lead[0]-lead[1])
            y['flip']=v['first']!=y['first']
            y['eligible']=eligible(v);y['sameText']=same(v,y);y['sourceOK']=eligible(b[y['source']]['natural'])
            allv.append(y)
        if eligible(v)and any(not y['sameText'] for y in x.values()):
            examples.append(dict(model=tag,s=s,name=v['name'],value=v['value'],prompt=v['prompt'],**{k:x[k]['response']if k in x else '' for k in arms},labels='/'.join(y['label']for y in x.values())))
        if eligible(v):
            details.append(dict(model=tag,seq=s,form=s%2,name=v['name'],value=v['value'],word=v['word'],otherFormOK=eligible(other),otherWord=other['word'],
              sameName=rows[rows[v['row']]['same']]['name'],otherName=rows[rows[v['row']]['other']]['name'],**{k:round(y['margin'],6)for k,y in x.items()}))
    for task in [0,2]:
        dom=[x for x in b.values() if x['natural']['task']==task]
        for form in [0,1]:
            d=[x for x in dom if x['natural']['form']==form]
            e=[x for x in d if eligible(x['natural'])]
            f=[x for x in e if x['off']['flip']];loss=[x for x in e if x['off']['label']=='switch']
            ctr=[x for x in e if x['control']['label']=='switch']
            exact=[x for x in e if not same(x['natural'],x['off'])and x['off']['stop']!='limit']
            d2=[x for x in e if eligible(b[x['natural']['seq']^1]['natural'])]
            yes=[x for x in e if all(x[k]['sourceOK']for k in ['same','other'])]
            usable=[x for x in yes if x['off']['flip']]
            b1=sum(x not in ctr for x in loss);b2=sum(x not in loss for x in ctr)
            info=dict(task=task,form=form,n=len(d),legacy=sum(x['natural']['legacy']for x in d),valid=len(e),new=sum(not x['natural']['legacy']for x in e),
                complete=sum(x['natural']['stop']!='limit'for x in d),natural=count(x['natural']['label']for x in d),dual=len(d2),
                bothFlip=sum(x['off']['flip']and b[x['natural']['seq']^1]['off']['flip'] for x in d2),
                bothSwitch=sum(x['off']['label']=='switch' and b[x['natural']['seq']^1]['off']['label']=='switch' for x in d2),
                pSwitch=binomtest(b1,b1+b2).pvalue if b1+b2 else 1,exactChanged=len(exact),pairedDonors=len(yes),usable=len(usable))
            for k in arms[1:]:
                here=[x for x in e if k in x]
                def restore(q):return [sum(x[k]['label']=='keep' for x in q if k in x),sum(same(x['natural'],x[k])for x in q if k in x)]
                info[k]=dict(n=len(here),flips=sum(x[k]['flip'] for x in here),labels=count(x[k]['label'] for x in here),
                    exact=sum(x[k]['sameText']for x in here),rescueAfterChange=restore(exact),rescueAfterFlip=restore(f),rescueAfterSwitch=restore(loss),
                    qualified=restore(usable),margin=float(np.mean([x['natural']['margin']-x[k]['margin']for x in here]))if here else None)
            stats.append(info)
            print(tag,task,form,len(e),len(d2),info['bothFlip'],'off/ctrl',len(f),info['control']['flips'],'switch',len(loss),len(ctr),'texts',len(exact),
               [info[k]['rescueAfterChange']for k in arms[3:6]],'cross',info['cross']['flips'],info['cross']['n'])
            for i,x in enumerate(e):
                v=x['natural']
                for y in e[:i]:
                    u=y['natural']
                    if u['first']!=v['first']:continue
                    pairs.append(dict(form=form,task=task,word=u['word'],first=u['first'],nameA=v['name'],nameB=u['name'],valueA=v['value'],valueB=u['value'],seqA=v['seq'],seqB=u['seq'],a=v['response'],b=u['response'],offA=x['off']['response'],offB=y['off']['response']))
    save(p/'comparison.csv',allv);save(p/'examined.csv',details);save(p/'events.csv',examples);save(p/'word_pairs.csv',pairs)
    write(p/'summary.json',stats)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:
        summary(tag)
