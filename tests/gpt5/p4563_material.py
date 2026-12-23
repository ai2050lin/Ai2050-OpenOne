"""Inputs sourced from P4559/P4561, P4440, P4455 and P4456, one tokenizer."""
from p4563_base import *
from tokenizers import Tokenizer
import p4456_birds as birds
FRUIT={'watermelon','kiwifruit','lychee','rambutan','longan','mangosteen','Granny Smith apple','McIntosh apple','grapefruit','cantaloupe','dragon fruit','papaya','banana','Albion strawberry','pineapple','pomegranate','fig','plum','guava','coconut','olive',*birds.prev.TEST[:16]}
COLOR='black blue brown gray green orange pink purple red white yellow'.split()
def source_rows():
    import re
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    a,base=inputs();out=[]
    for j,r in enumerate(base):
        m=a[j//4];i=j%4
        out.append(dict(key='P4561-'+str(j),obj=m['code'],group='flower',label=m['names'][i//2],part='flower',
            variant='flowers' if i%2==0 else 'leaves',form=i//2,order='NP',gold=m['gold'],pos=r['pos'],ids=r['ids'],text=tok.decode(r['ids']),family=m['family']))
    for src,panel in [('P4440',read(BASE/'p4440/food.questions.json')),('P4455',birds.prev.questions()),('P4456',birds.questions())]:
        require(panel['design']['colors']==COLOR,'palette')
        for v in panel['cases']:
            if src=='P4440'and v['gold']<0:continue
            n=v['spans']['N'];name=v['noun']
            require(n==list(range(min(n),max(n)+1))and tok.decode([v['ids'][j]for j in n]).find(name)>=0,'name')
            group='bird' if src=='P4456' else 'fruit' if name in FRUIT else 'food'
            out.append(dict(key=src+'-'+v['case_id'],obj=src+'-'+str(v['item']),group=group,label=name,part=v['phrase'],
                variant=v['stage'],form=v['form'],order=v['order'],gold=v.get('gold',-1),ids=v['ids'],text=v['text'],family=v.get('genus',name),
                pos=[0,0,0,0,min(n),max(n),max(n)+1,len(v['ids'])-1]))
    require(len(out)==len(set(v['key']for v in out))==2648,'coverage')
    for v in out:
        ids=v['ids'];pos=v['pos']
        require(tok.encode(v['text'],add_special_tokens=False).ids==ids and len(ids)<=64 and pos[7]==len(ids)-1>pos[5]>=pos[4],'token')
        require(not set(re.findall('[a-z]+',v['text'].lower())).intersection(COLOR),'leak')
    return out
def run(d,store):
    rows=source_rows()
    x=dict(rows=rows,colors=COLOR,byGroup=dict(Counter(r['group']for r in rows)))
    print(x['byGroup'],flush=True)
    if store:save(d/'bank.json',x)
    else:require(read(d/'bank.json')==x,'bank')
if __name__=='__main__':
    rows=source_rows()
    spec=dict(SPEC,roster='Exposure by historical panel. Common culinary fruit label used only as a filter. P4455 has no truth labels. No color words. Keep both orderings and forms. Correctness assessed per row. No claims about answers from failed prompts.',
        inputs={s:sha(p)for s,p in [('flower',SRC59/'roster/local/bank.json'),('fruit',BASE/'p4440/food.questions.json'),('birds',HERE/'p4456_references.tsv')]})
    plan=protocol('material',spec,['material'])
    for key in ['p4455_panel.py','p4456_birds.py']:plan['code'][key]=sha(HERE/key)
    calc(plan,run)
