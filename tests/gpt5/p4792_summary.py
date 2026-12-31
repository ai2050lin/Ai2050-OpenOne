"""Pool only for descriptive counts. Publish the per-form denominators and both donor tiers."""
from p4792_stats import *
def combine():
    items=[];byform=[];control=[];cases=[];rows2=[];z=[]
    for tag in MODELS:
        p=R/tag;d=blocks(p);m=read(p/'summary.json');cross=read(p/'cross.json')
        for task in [0,2]:
            for f in (0,1,None):
                subset=[v for v in m if v['task']==task and (f==None or v['form']==f)]
                total=lambda k:sum(v[k]for v in subset)
                agg=lambda k,t:sum(v[k][t]for v in subset)
                detail=lambda k,t,i:sum(v[k][t][i]for v in subset)
                a=[x for x in d.values() if x['natural']['task']==task and (f==None or x['natural']['form']==f)and eligible(x['natural'])]
                dx=[x for x in a if x['off']['stop']!='limit' and not same(x['natural'],x['off'])]
                assert len(dx)==total('exactChanged')
                q=[x for x in dx if all(eligible(d[x[k]['source']]['natural'])for k in ['same','other'])]
                line=dict(model=tag,attr=task,form=f if f!=None else 'AB',n=total('n'),naturalComplete=total('complete'),valid=total('valid'),
                   off=agg('off','flips'),control=agg('control','flips'),lexical=sum(v['off']['labels'].get('switch',0)for v in subset),
                   ctrlLexical=sum(v['control']['labels'].get('switch',0)for v in subset),paired=len(dx),
                   paraphrase=detail('paraphrase','rescueAfterChange',1),same=detail('same','rescueAfterChange',1),other=detail('other','rescueAfterChange',1),
                   bothQualified=len(q),bothSame=sum(same(x['natural'],x['same'])for x in q),bothOther=sum(same(x['natural'],x['other'])for x in q),
                   crossN=agg('cross','n'),crossFlip=agg('cross','flips'),bothForms=subset[0]['dual'],bothFlip=subset[0]['bothFlip'],bothSwitch=subset[0]['bothSwitch'])
                if f==None:items.append(line);print(*list(line.values()))
                else:byform.append(line)
        for j,x in d.items():
            v=x['natural']
            if eligible(v)and v['first']!=x['off']['first']:
                cases.append(dict(model=tag,i=j,name=v['name'],value=v['value'],form=j%2,natural=v['response'],off=x['off']['response'],treated=x['off']['label'],control=x['control']['response'],same=x['same']['response'],other=x['other']['response']))
        for name,out in [('same_word',control),('relations',rows2)]:
            path=p/'same_word.csv'if name=='same_word'else atlas/(tag+'_relations.csv')
            if not path.exists():continue
            for x in csv.DictReader(path.open(encoding='utf-8-sig')):
                if name=='same_word' and x['disjoint']!='True':continue
                out.append({**x,'model':tag})
        for x in csv.DictReader((p/'margins.csv').open(encoding='utf-8-sig')):
            if int(x['seq'])in [398,400,401,298,304,280,440]:
                y=d[int(x['seq'])][x['arm']]
                z.append(dict(model=tag,prompt=y['prompt'],position=y['position'],answer=y['response'],**x))
    for name,out in [('pooled',items),('by_form',byform),('changed',cases),('same_word',control),('examples',z),('relations',rows2)]:save(atlas/(name+'.csv'),out)
    write(R/'pooled.json',items)
    print('aggregate', {k:sum(x[k]for x in items) for k in list(items[0])[3:]})
if __name__=='__main__':combine()
