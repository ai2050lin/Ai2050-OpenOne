"""Compare receiver groups under different states. Keep different-label and identical-token controls separate."""
from p4792_stats import *
def evaluate(tag):
    p=R/tag;d=blocks(p);summ=[];res=[]
    for task in (0,2):
        for form in (0,1):
            q=[x for x in d.values() if x['natural']['task']==task and x['natural']['form']==form and eligible(x['natural'])]
            for subset in ['all','both_qualified','different_first','same_first_token']:
                matched=[];valid=[]
                for x in q:
                    n=x['natural']
                    a,b=[d[x[k]['source']]['natural']for k in ['same','other']]
                    samefirst=n['first']==a['first'];both=eligible(a)and eligible(b)
                    if subset!='all'and not both:continue
                    if subset=='different_first'and samefirst:continue
                    if subset=='same_first_token'and not samefirst:continue
                    valid.append(x)
                    if not same(x['off'],n)and x['off']['stop']!='limit':matched.append(x)
                item=dict(task=task,form=form,subset=subset,n=len(valid),changed=len(matched))
                for k in ('paraphrase','same','other'):
                    item[k]=dict(cos=float(np.mean([x[k]['cos']for x in valid])) if valid else None,exact=sum(same(x[k],x['natural'])for x in matched),value=sum(x[k]['label']=='keep'for x in matched))
                summ.append(item)
            for x in q:
                n=x['natural']
                if not same(n,x['off'])and x['off']['stop']!='limit':
                    y=dict(model=tag,i=n['seq'],name=n['name'],task=task,form=form,value=n['value'],natural=n['response'],off=x['off']['response'],control=x['control']['response'],offLabel=x['off']['label'])
                    for k in ('paraphrase','same','other'):
                        donor=d[x[k]['source']]['natural'];y.update({k+'Id':donor['seq'],k+'Qualified':eligible(donor),k+'Prompt':donor['prompt'],k+'Donor':donor['response'],k+'Cos':x[k]['cos'],k+'Result':x[k]['response'],k+'Exact':same(n,x[k])})
                    res.append(y)
    write(p/'cross.json',summ)
    if res:save(p/'rescues.csv',res)
    print(tag,[(x['task'],x['form'],x['n'],x['changed'],round(x['same']['cos'],2)if x['n']else None,round(x['other']['cos'],2)if x['n']else None,x['same']['exact'],x['other']['exact'])for x in summ if x['subset']=='both_qualified'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:evaluate(tag)
