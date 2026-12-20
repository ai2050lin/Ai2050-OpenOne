"""Freeze an input-row counterfactual, and check remaining natural material independently of model responses."""
import p4480_tangent as tan
from p4480_tangent import (flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE as LAST,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center)
BASE=LAST.parent/'p4481'
ROOT=BASE/'source';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='ad70623ea5dd962d1372328c999700ae0f762935a9109c6eaabd4fae21aed5b6'
EXTRA=tan.EXTRA+['p4480_tangent.py']
RULE=('Use 680 P4478 sentence questions; 85 same-reference flower genus pairs with both common and scientific names '
 'and matched plant part. Choose a single differential name input token per text: last right-aligned unequal '
 'pair where each appears once in its sentence, prefer absent from opposite name; fallback last unequal pair '
 'unique per sentence, then any unequal right-aligned pair, then left-aligned. Report any repeated tokens. '
 'No answer-based choice. Tabulate how many other subjects read the same input row and whether alternate name '
 'does. Also inventory strict remaining P4476 plant roster excluding previously seen genera, aliases and first 5 '
 'epithet characters in P4476-78 questions. No new biological truth. CPU 900s 1GiB.')
def plan_for(entry,tag,title,hyp,method,rule,q,s,extra=(),cuda=False,layers=(0,),boundary='Tokens only'):
    pl,_,s=make(entry,tag,title,hyp,method,rule,q,s,EXTRA+list(extra),cuda,list(layers),boundary)
    key='p4481-'+tag
    pl['dataset'].update(id=key,exposure='P4478 sentence natural questions and previous effects exposed. New embedding responses held.')
    pl['acquisition']['capture']['readouts']=['noun','answer']
    pl['analysis']['method_version']=key+'-v1'
    pl['objective']='追踪物名输入改变后两头的读入与第 9998 单元和颜色输出的变化，检验同色近邻和跨名的边界。'
    pl['alternatives']='拼写或长度、同属共享、无方向扰动、其他传播路径、低精度舍入。'
    validate_plan(pl);return pl,q,s
def sources():return [(nat.m,'pool.json')]+[(m,'questions.json') for m in [nat,n,fresh,sent]]
def design():
    return plan_for(__file__,'source','P4481 物名单个输入行的共享范围与旧资料未问花果对',
        '单个物名词元的复用可能导致跨名漏选和近邻误触。',
        '只按分词和已存在的物种关系选择，不用模型得分；另查剩余别名和花果标签。',RULE,dataset(sent),
        dict(seed=4481,prior=REF,history=[file_sha(m.D/'index.json') for m,_ in sources()]))
def prior():
    need(file_sha(LAST/'verification.json')==REF,'P4480')
    for m,key in sources():
        v=read(m.D/'index.json')
        need(v['state']=='completed' and v['files'][key]==file_sha(m.D/key),'provenance')
def select(rows):
    ids=np.arange(len(rows));paired=ids^2;org=gpu.alignment(rows)
    get=lambda x:[x['ids'][j] for j in x['spans']['N']]
    sel=[]
    for i,v in enumerate(rows):
        u=rows[paired[i]];a=get(v);b0=get(u)
        need(u['name']==v['name'] and u['genus']==v['genus'] and u['family']==v['family'] and u['field']==v['field'] and
             v['taxon']!=u['taxon'] and (i>=340 or v['gold']==u['gold']),'pair')
        cand=[]
        for left in [False,True]:
            for j in range(min(len(a),len(b0))):
                p=j if left else -1-j
                x,y=a[p],b0[p]
                if x==y:continue
                unique=v['ids'].count(x)==u['ids'].count(y)==1
                absent=x not in b0 and y not in a
                cand.append(((int(left),not unique,not absent,j),x,y,v['spans']['N'][p]))
        need(bool(cand),'tokens')
        z,x,y,k=min(cand)
        sel.append(dict(id=v['case_id'],row=x,peer=y,pos=k,pad=k+64-len(v['ids']),count=v['ids'].count(x),rule=list(z)))
    need(all(sel[i]['row']==sel[j]['peer']==sel[org[i]]['row'] for i,j in enumerate(paired)),'reversal')
    return sel
def inventory():
    pool=read(nat.m.D/'pool.json')
    old=sum([read(x.D/'questions.json')['cases'] for x in [nat,n,fresh,sent]],[])
    taxa={v['taxon'] for v in old};fam={v['family'] for v in old};gen={v['genus'] for v in old}
    roots={v.split()[1][:5] for v in taxa}
    aliases={s for v in pool if v['taxon'] in taxa for s in v['syn']}
    return [dict(v,other_family=v['family'] not in fam) for v in pool if v['new'] and v['genus'] not in gen and
          not aliases.intersection(v['syn']) and v['taxon'].split()[1][:5] not in roots]
def run(q,s):
    log=logger(D,900);log('select',0,2)
    save(D/'questions.json',q);save(D/'rows.json',select(q['cases']));log('inventory',1,2)
    save(D/'remaining.json',inventory());log('done',2,2)
def score(q,s,first):
    rows=q['cases'];sel=select(rows);pool=read(D/'remaining.json')
    need(sel==read(D/'rows.json') and q==read(D/'questions.json') and pool==inventory(),'data')
    tab=[];report={};stats=[]
    for i,v in enumerate(rows):
        a=sel[i];x=a['row'];others={u['taxon'] for u in rows if x in u['ids'] and u['taxon']!=v['taxon']}
        tab.append(dict(**a,alias=x in rows[i^1]['ids'],neighbor=x in rows[i^2]['ids'],others=len(others),name=v['name'],
                        field=v['field'],noun=v['noun'],taxon=v['taxon']))
    for key in ['taxon','common']:
        rr=[t for t in tab if t['field']=='flower' and t['name']==key]
        stats.append(dict(name=key,n=len(rr),unique=len({x['row'] for x in rr}),alias=sum(x['alias'] for x in rr),
             neighbor=sum(x['neighbor'] for x in rr),other=sum(x['others']>0 for x in rr),multi=sum(x['count']>1 for x in rr),
             dual=sum(x['alias'] and not x['others'] for x in rr)))
    for k,grp in [('all',pool),('newfamily',[u for u in pool if u['other_family']])]:
        strong=lambda v:v['support']>=2 and len(v['fruit_sources'])>=2
        report[k]=dict(n=len(grp),families=len({u['family'] for u in grp}),genera=len({v['genus'] for v in grp}),
            two=sum(bool(v['fruit']) for v in grp),different=sum(bool(v['fruit']) and v['fruit']!=v['flower'] for v in grp),
            multiple=sum(bool(v['fruit']) and strong(v) for v in grp),syn3=sum(len(v['syn'])>=3 for v in grp))
    return dict(row=digest(sel),inventory=report,inputs=stats),tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
