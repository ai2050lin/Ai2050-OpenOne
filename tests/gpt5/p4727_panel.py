from p4726_panel import *
import numpy as np
old=R
R=P/'p4727'
def materials():
    orig=read(old/'pairs.json')
    seen={u['n'].split()[0]for j in range(4722,4727)for p in read(P/f'p{j}/pairs.json')for u in p['pair']}
    clue=lambda n:any(w in n.lower()for w in vocab+['gold','violet','grey','lilac','rose','scarlet','cream','autumn','silver','crimson'])
    pool=collections.defaultdict(list);cnt=collections.Counter();extra=[]
    for i,x in enumerate(csv.DictReader(case.open(encoding='utf-8-sig')),2):
        n=x['taxon']
        if not valid(n)or clue(n)or x['ok']!='True'or x['altConflict']!='False'or x['partConflict']!='False'or x['color']not in colors or x['family']in ('Pinaceae','Cupressaceae','Osmundaceae','Thelypteridaceae'):continue
        c=next((s for s,u,l in json.loads(x['aliases']) if u=='common' and s.isascii() and not clue(s)and 2<len(s)<=38),None)
        if not c:continue
        cnt[c.lower()]+=1
        obj=dict(n=n,alias=c,id=i,src='P4535',gold=[[x['color']],[],[],[]])
        if i in (1985,1986):extra.append(obj)
        if n.split()[0]not in seen:pool[n.split()[0]].append(obj)
    assert len(extra)==2
    items=[min(v,key=lambda u:key(u['n']))for rr in pool.values()if(v:=[a for a in rr if cnt[a['alias'].lower()]==1])]
    items.sort(key=lambda u:key('4727'+u['n']))
    out=orig[:122]
    while len(out)<250:
        u=items.pop();v=next(a for a in items if a['gold'][0]!=u['gold'][0])
        items.remove(v)
        out.append(dict(group='fresh',site='US',dual=True,pair=[u,v]))
    return out,extra
def make(tag,pairs,extra):
    d=panel(tag,pairs)
    rows=[r for r in d['rows']if r['form']in ('n','alias')and r['fmt']==0]
    assert len(rows)==2000
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    names=[a[f]for a in pairs[71]['pair']+extra for f in ['n','alias']]+['Calochortus','Unknown']
    for name in names:
        for q in ['Flower hue','Color of the flowers','The petals are usually','The typical color of its blossoms is']:
            text='United States.\nPlant name:\n'+name+'\n'+q+':'
            rows.append(dict(text=text,name=name,question=q,ids=tok.encode(text).ids))
    d['rows']=rows
    for w,c in zip(vocab,d['cols']):assert tok.encode(' '+w,add_special_tokens=False).ids==c
    return d
if __name__=='__main__':
    check_write(R,12<<30)
    assert not (R/'seal.json').exists()
    pairs,extra=materials()
    write(R/'pairs.json',pairs);write(R/'extra.json',extra)
    for tag in MODELS:
        doc=make(tag,pairs,extra);write(R/f'{tag}.json',doc)
        print(tag,doc['model'],max(len(x['ids'])for x in doc['rows']))
