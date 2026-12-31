"""Primary paired endpoints. All supplemental breakdowns retain the original contrast."""
from p4789_check import *
def records(tag):return [json.loads(x)for x in (R/tag/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
def grid(lines):
    g=collections.defaultdict(dict)
    for y in lines:g[y['row'],y['form']][y['arm']]=y
    return g
def summarize(tag):
    p=R/tag;d=records(tag);g=grid(d);ss={}
    def ok(i):return all(g[i,f]['raw']['status']=='hit'for f in (0,1))
    def box(f,ix):
        group=[g[i,f]for i in ix]
        res={}
        for name in arms:
            r=[x[name]for x in group if name in x]
            if not r:continue
            res[name]=dict(n=len(r),label=counts(y['status'] for y in r),flips=sum(y['flip'] for y in r),changed=sum(y['changed']for y in r),
                drop=float(np.mean([y['drop']for y in r])),median=float(np.median([y['drop']for y in r])))
        return res
    def compare(ix,f):
        n=len(ix);o=set(i for i in ix if g[i,f]['off']['status']!='hit');a=set(i for i in ix if g[i,f]['active']['status']!='hit')
        b=len(o-a);c=len(a-o);alpha=.05/3
        pval=binomtest(b,b+c).pvalue if b+c else 1
        pw=float(achieved_power(n,.15,.2,alpha))if n else 0
        harm=sorted(o-a)
        rescue={}
        for k in arms[3:]:
            eligible=[i for i in harm if k in g[i,f] and ok(g[i,f][k]['source']//2)]
            rescue[k]=dict(rows=eligible,recovered=[i for i in eligible if g[i,f][k]['status']=='hit'])
        joint=[i for i in harm if all(i in rescue[k]['rows']for k in ['self','peer','wrong'])]
        return dict(n=n,b=b,c=c,p=pval,pAdj=min(1,pval*3),power=pw,effect=(b-c)/n if n else None,
            gate=bool(pw>=.8 and b-c>=.05*n and pval<alpha),off=sorted(o),active=sorted(a),joint=joint,rescue=rescue,arms=box(f,ix))
    for kind in ('fresh','poly','anchor'):
        allids=[x['id']for x in rows if x['group']==kind];ix=[i for i in allids if ok(i)]
        q=dict(total=len(allids),matched=ix,type=compare(ix,0),kind=compare(ix,1),unfiltered=[box(f,allids)for f in range(2)])
        q['consistent']=q['type']['gate']and q['kind']['b']>q['kind']['c']
        q['groups']={v:dict(total=sum(rows[i]['value']==v for i in allids),arms=box(0,[i for i in ix if rows[i]['value']==v]))for v in sorted(set(rows[i]['value']for i in allids))}
        if kind=='poly':
            pairs=[i for i in allids if i<rows[i]['flip']and i in ix and rows[i]['flip']in ix]
            q['pairs']=pairs
            q['pairedArms']=[box(f,[v for i in pairs for v in (i,rows[i]['flip'])])for f in range(2)]
        q['byGap']={k:box(0,[i for i in ix if g[i,0]['raw']['low']==k])for k in [False,True]}
        print(tag,kind,len(ix),q.get('pairs',[]))
        for name in ['type','kind']:
            r=q[name];print(name,r['b'],r['c'],r['pAdj'],round(r['power'],3),r['joint'],[(k,v['flips'],v['label'])for k,v in r['arms'].items()if k in ['off','active']])
        ss[kind]=q
    # Same length, same first output and similar natural confidence, within another noun.
    matches=[]
    fresh=ss['fresh']['matched']
    for i in fresh:
        x=g[i,0]['raw']
        def take(eq):
            u=[j for j in fresh if i!=j and (rows[i]['value']==rows[j]['value'])==eq and
               x['nameLength']==g[j,0]['raw']['nameLength'] and x['trace']['tokens'][0]==g[j,0]['raw']['trace']['tokens'][0]and abs(x['rawMargin']-g[j,0]['raw']['rawMargin'])<=.5]
            return min(u,key=lambda j:abs(x['rawMargin']-g[j,0]['raw']['rawMargin']))if u else None
        matches.append(dict(row=i,same=take(True),diff=take(False)))
    ss['matches']=matches
    ss['audit']=read(p/'check.json')
    write(p/'stats.json',ss)
    # Every changed case; labels are mechanical and do not certify correctness.
    lines=['# '+tag+' · 实际续写和反例','','原样与任一干预有首词或短语标签变化的输入均列出，另列所有旧例。每格为提示后的续写，省去两端空白，括号内为自动短语分类。空缺为未测。','','|行与表达|原样|撤群|等幅|同物|同类|异类|同词异义|','|---|---|---|---|---|---|---|---|']
    for (i,f),a in g.items():
        if rows[i]['group']!='anchor' and not any(y['flip']or y['status']!=a['raw']['status']for y in a.values()):continue
        def text(y):return y['answer'].strip().replace('|','/').replace('\n',' ')+'〔'+y['status']+'〕'
        lines.append('|'+str(i)+' '+a['raw']['prompt']+'|'+'|'.join(text(a[k]) if k in a else ''for k in arms)+'|')
    (p/'examples.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return ss
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:summarize(tag)
