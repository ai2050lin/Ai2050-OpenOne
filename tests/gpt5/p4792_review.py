"""Show any real change side by side. A wording change alone is not a knowledge loss."""
from p4792_detail import *
def md(x):return x.replace('|','／').replace('\n',' ↵ ').strip()
def review(tag):
    p=R/tag;d=blocks(p);obs=read(p/'outputs.json');doc=read(R/(tag+'.json'))
    tr=np.load(p/'trace.npz');scores=tr['scores'];ids=tr['candidates'];m=[];first=[];ctx=[]
    notes=['### '+tag+' 实际内容起点 · 撤群或对照后首选改变的完整记录','',
    '主行须自然生成到边界、唯一命中预置参考、首词就在内容位置。keep 为宽词表命中。switch、unknown 等都需复读原句。结尾「…」标注达到长度上限。','']
    for i,x in d.items():
        v=x['natural'];r=rows[i//2]
        if not eligible(v):continue
        samex=d[r['same']*2+i%2]['natural'];other=d[r['other']*2+i%2]['natural']
        flag=any(v['first']!=x[k]['first']for k in ('off','control','cross')if k in x)
        if flag:
            notes.extend([f"#### {i} · {v['name']} · {v['value']}",'',md(v['prompt']),'','|分支|首词元|实际续写|标签|','|---|---|---|---|'])
        natural=v['first'];rival=x['off']['first']if natural!=x['off']['first']else obs[v['case']]['rival'][0][0]
        for k,y in x.items():
            supply=d[y['source']]['natural']
            name=supply['name'] if k in ['paraphrase','same','other']else ''
            a,b=map(float,scores[y['case'],np.searchsorted(ids,[natural,rival])])
            if flag:notes.append(f"|{k} {name}|{y['first']}|{md(y['response'])}{'…' if y['stop']=='limit'else ''}|{y['label']}|")
            m.append(dict(seq=i,arm=k,first=natural,competitor=rival,l0=a,l1=b,difference=a-b,source=name,naturalText=supply['response'],sourceQualified=eligible(supply),supplyCosine=y['cos']))
        if flag:notes.extend(['','同值供体 '+samex['name']+' → '+md(samex['response'])+'。异值供体 '+other['name']+' → '+md(other['response'])+'。',''])
        if v['first']!=x['off']['first']or x['off']['label']=='switch':
            first.append(dict(i=i,task=r['task'],model=tag,n=v['name'],ref=r['value'],q=v['prompt'],ans=v['response'],off=x['off']['response'],control=x['control']['response'],label=x['off']['label'],paraphrase=x['paraphrase']['response'],same=x['same']['response'],other=x['other']['response'],sameQualified=eligible(samex),otherQualified=eligible(other)))
        if 'cross'in x:
            ctrl=rows[r['cross']]['value'];ol=sorted(set(doc['groups'][v['value']]['units'])&set(doc['groups'][ctrl]['units']))
            ctx.append(dict(i=i,model=tag,name=r['name'],task=r['task'],value=v['value'],other=ctrl,common=ol,
                  ownFlip=v['first']!=x['off']['first'],crossFlip=v['first']!=x['cross']['first'],raw=v['response'],own=x['off']['response'],cross=x['cross']['response']))
    (p/'review.md').write_text('\n'.join(notes)+'\n',encoding='utf8')
    save(p/'margins.csv',m)
    if first:save(p/'changed.csv',first)
    if ctx:save(p/'protection.csv',ctx)
    print(tag,len(first),'of',sum(eligible(x['natural'])for x in d.values()))
    for x in first:print(x['i'],x['n'],x['label'],md(x['ans'])[:45],'=>',md(x['off'])[:48])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:review(tag)
