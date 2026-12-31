"""P4788 paired analysis. Eligibility is based exclusively on untreated trajectories."""
from p4788_judge import *
from scipy.stats import binomtest
import csv,math
rows=read(R/'panel.json')
texts=read(R/'prompts.json')
test=[r['id']for r in rows if r['split']=='test']
primary=sorted({rows[i]['name']:i for i in reversed(test)}.values())
tasks=['颜色','类别','用途']
atlas=ROOT/'research/gpt5/native_atlas/p4788'
def data(tag):
    p=R/tag
    for file,h in read(p/'done.json').items():assert sha(p/file)==h
    d=read(p/'outputs.json')
    tk=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    for k,x in enumerate(d):
        r=rows[x['row']]
        x.update(case=k,prompt=texts[x['seq']],value=r['value'],attribute=tasks[r['task']],name=r['name'],label=judge(r,x),hits=matches(x['text'],r['task']),onset=locate(r,x,tk))
        x['exact']=x['trigger']!=None and x['trigger']==x['onset']
    return d
def table(d,style='stem'):
    g={}
    for x in d:
        if x['style']not in ['donor',style]:continue
        g.setdefault(x['row'],{})['donor'if x['style']=='donor'else x['arm']]=x
    return {i:v for i,v in g.items() if 'natural'in v}
def valid(g,i):
    return all(g[i][a]['exact']for a in ['natural','donor'])
def count(seq):return dict(collections.Counter(seq))
def condition(g,ix,arms):
    out={}
    for k in arms:
        u=[i for i in ix if g[i][k]['text'].strip()!=g[i]['natural']['text'].strip()]
        out[k]=dict(count=count(g[i][k]['label']for i in ix),changed=u,kept=sum(g[i][k]['label']=='keep'for i in u),
               switch=[i for i in ix if g[i][k]['label']=='switch'],broad=[i for i in ix if g[i][k]['label']=='broad'],
               missed=[i for i in ix if g[i][k]['trigger']==None])
    return out
def compare(g,ix,alpha=.05/3):
    qualified=[i for i in ix if all(g[i][a]['label']=='keep'for a in ['natural','donor'])]
    q=[i for i in ix if valid(g,i)]
    o=condition(g,q,arms)
    s=set(o['content']['switch']);c=set(o['lateEnergy']['switch'])
    b=len(s-c);f=len(c-s);p=binomtest(b,b+f).pvalue if b+f else 1.
    pw=float(achieved_power(len(q),.15,.2,alpha))if q else 0.
    signatures={}
    for i in q:
        key=''.join('1'if g[i][k]['label']=='switch'else '0'for k in ['open','content','both'])
        signatures.setdefault(key,[]).append(i)
    return dict(total=len(ix),raw=count(g[i]['natural']['label']for i in ix),double=len(qualified),matched=q,n=len(q),arms=o,
             b=b,c=f,p=p,power=pw,passGate=bool(q and pw>=.8 and b-f>=.05*len(q)and p<alpha),patterns=signatures,
             ocAnswered=sum(all(g[i][k]['label']in ('keep','switch')for k in ['content','lateEnergy'])for i in q))
def rescue(g,st,ix,arms):
    pool=[i for i in ix if g[i]['both']['label']=='switch']
    def source(i,k):return i if k=='self'else rows[i][k]
    def clear(i,k):return valid(st,source(i,k)) and g[i][k].get('applied')
    full=[i for i in ix if all(clear(i,k)for k in arms)]
    loss=[i for i in full if i in pool]
    def outcome(k,l):
        return dict(n=len(l),kept=[i for i in l if g[i][k]['label']=='keep'],switch=[i for i in l if g[i][k]['label']=='switch'],
                    donorWins=[i for i in l if g[i][k]['label']=='switch'and g[i][k]['hits']==[rows[source(i,k)]['value']]])
    return dict(pool=pool,aligned=full,usable=loss,matched={k:outcome(k,loss)for k in arms},
                separate={k:outcome(k,[i for i in pool if clear(i,k)])for k in arms},
                available={k:outcome(k,[i for i in ix if clear(i,k)])for k in arms})
def one(tag):
    d=data(tag);a=table(d);q=table(d,'qa')
    assert len(test)==369 and len(primary)==317 and len(q)==90
    u=compare(a,test)
    direct=[i for i in q if q[i]['natural']['label']=='keep']
    exact=[i for i in direct if q[i]['natural']['exact']]
    paired=[[i,j] for i in u['matched']for j in u['matched']if i<j and rows[i]['name']==rows[j]['name']]
    x=dict(tag=tag,n=len(d),stops=count(y['stop']for y in d),main=compare(a,primary),all=u,by=[compare(a,[i for i in test if rows[i]['task']==v],.05/9)for v in range(3)],
       added=compare(a,[i for i in test if rows[i]['prev']is None]),pairs=paired,
       rescue=rescue(a,a,u['matched'],['self','same','second','other']),
       qa=dict(total=len(q),ok=direct,triggered=[i for i in direct if q[i]['natural']['trigger']!=None],exact=exact,arms=condition(q,exact,qaArms),
       rescue=rescue(q,a,exact,['self','other'])))
    write(R/tag/'stats.json',x)
    print(tag,x['stops'],'qa',len(direct),len(exact),'paired',len(paired))
    for r in [x['main'],u,*x['by'],x['added']]:
        print(r['total'],r['double'],r['n'],r['b'],r['c'],round(r['power'],3),[len(v['switch'])for v in r['arms'].values()],r['arms']['content']['count'])
    print('rescue',len(x['rescue']['aligned']),x['rescue']['pool'],x['rescue']['usable'])
    return d,x
if __name__=='__main__':
    if len(sys.argv)>1:one(sys.argv[1])
    else:
        allsets=[]
        with (R/'case_results.jsonl').open('w',encoding='utf8')as h:
            for tag in MODELS:
                d,v=one(tag);allsets.append(set(v['all']['matched']))
                for x in d:print(json.dumps(dict(tag=tag,**x),ensure_ascii=False),file=h)
        write(R/'common.json',sorted(set.intersection(*allsets)))
