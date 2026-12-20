"""P4477. Exposed ranking failures, unsupervised correction and a frozen new plant roster."""
import p4476_identity as ident
from p4476_identity import fc,nat
from p4476_natural import (BASE as OLD,mat,need,read,save,check_write,file_sha,digest,HUES,src,execute,logger,
    parent,Tokenizer,validate_plan,HERE,lines,b,np,threadpool_limits,floats,Counter,groupings,itertools,re)
from p4476_forecast import ci
BASE=OLD.parent/'p4477';ROOT=BASE/'rank';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='8649d4aaf5244b2c56c200c8e0173de6bc30224c4f6aefd3bf661ff2ab9bd4ad'
RULE=('P4476 development only, actual flowers 340 species four routes. Split wrong hs32 hits by rank 2-5 or >5, '
 'who won, same-genus, family or other and reference color. No candidate labels, simultaneous matching, '
 'genera or correct identity in scoring. Opposite name/order, pooled within-view centering. Compare characters, '
 'input mean, noun hs28, terminal hs28/32, equal mean of these three cosines, density correction CSLS10, '
 'symmetric within-view regularized whitening, and subtract half the closest within-view neighbor. Select by '
 'highest average of individual top1 and all-eight on exposed dyads; then top1, sorted name. Report same and '
 'cross-name lexically clean. Freeze unseen P4476 pool genera, no prior aliases in P4476 questions, exclude '
 'both Latin species epithet first five letters seen in P4476. Prefer families unseen in P4476, then evidence '
 'then less shared forms. One pair/genus, allow different lengths for retrieval (not aligned token swaps). '
 'Target 170 main pairs +8 pilot, roughly balanced same/different; >=80 main, >=30 same for development, '
 '>=30 families-unseen pairs to judge that subset. No new truth evidence. CPU 3 threads 900s 1 GiB.')
def make(entry,tag,title,hyp,method,rule,q,s,extra=(),gpu=False,layers=(0,),boundary='Natural',generation=0):
    files=['p4476_natural.py','p4476_forecast.py','p4476_identity.py','p4477_rank.py']+list(extra)
    plan,_,_=nat.make(entry,tag,title,hyp,method,rule,q,s,files,gpu,layers,boundary,generation)
    plan.update(objective='单物花色跨名称定位、近邻混淆和原生颜色通道干扰。',alternatives='名称词形、常见候选、同属共同特征、共享颜色方向、提问位置。')
    plan['dataset'].update(id='p4477-'+tag,exposure='Exposed P4476 ranking development; new roster excludes P4476 question genera and epithet prefixes. No independent truth claim.')
    plan['analysis']['method_version']='p4477-'+tag+'-v1'
    validate_plan(plan)
    return plan,q,s
def design():
    return make(__file__,'rank','P4477 同属异名检索的错选来源与无标签近邻校正',
       '校正近邻拥挤度或压低共享方向可改善跨名称单物定位。','分层诊断首位错名和五名外失败，在旧题选定不读答案的算法。',RULE,
       fc.data(),dict(source=REF,pool=file_sha(nat.m.D/'pool.json'),seed=4477),[],False,[0,28,32],'Old flower natural states only. Freeze new IDs without reading new states.')
def prior():
    need(file_sha(OLD/'completion.json')==REF,'origin')
    b.prior(ident);b.prior(nat);b.prior(nat.m)
def reserve():
    old=read(nat.D/'questions.json')['cases']
    used={x['genus'] for x in old};families={x['family'] for x in old};roots={x['taxon'].split()[1][:5] for x in old}
    data=read(nat.m.D/'pool.json')
    aliases={a for v in data if v['taxon'] in {x['taxon'] for x in old} for a in v['syn']}
    usable=[v for v in data if v['new'] and v['genus'] not in used and not aliases.intersection(v['syn'])
            and v['taxon'].split()[1][:5] not in roots]
    def priority(x,y):
        return (x['family'] in families,-min(x['support'],y['support']),x['shared']+y['shared']>0,
             -x['support']-y['support'],digest([4477,x['taxon'],y['taxon']]))
    sets={'same':[],'diff':[]}
    for g,rr in groupings(usable).items():
        for tag in sets:
            opts=[(x,y) for x,y in itertools.combinations(rr,2) if x['family']==y['family'] and
                (x['flower']==y['flower'])==(tag=='same') and x['taxon'].split()[1][:5]!=y['taxon'].split()[1][:5]]
            if opts:
                x,y=min(opts,key=lambda z:priority(*z))
                sets[tag].append((priority(x,y),g,x,y))
    chosen=[];taken=set()
    for k in sets:sets[k].sort(key=lambda z:z[0])
    for step in range(89):
        for tag in ['diff','same']:
            t=next((a for a in sets[tag] if a[1] not in taken),None)
            if t is None:continue
            _,g,x,y=t;taken.add(g)
            if int(digest([g,4477])[0],16)%2:x,y=y,x
            chosen.append(dict(panel=tag,genus=g,newfamily=x['family'] not in families,plants=[x,y]))
    chosen.sort(key=lambda a:(a['newfamily'],digest([a['genus'],4477])))
    for i,a in enumerate(chosen):a.update(stage='pilot' if i<8 else 'main',pair=i)
    return chosen
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)
def views(x):
    v=ident.views(x.astype(float))
    return unit(v-v.mean(1,keepdims=True))
def sim(v):return v[:2]@v[[3,2]].transpose(0,2,1)
def decor(v):
    vals,U=np.linalg.eigh(v@v.transpose(0,2,1))
    return unit(U@((U.transpose(0,2,1)@v)/np.sqrt(.25+np.maximum(0,vals))[:,:,None]))
def contrast(v):
    a=v@v.transpose(0,2,1);n=a.shape[1]
    a[:,np.arange(n),np.arange(n)]=-np.inf
    return unit(v-.5*v[np.arange(4)[:,None],a.argmax(2)])
def density(a):
    v=lambda x:np.partition(x,-10,axis=-1)[...,-10:].mean(-1)
    return 2*a-v(a)[:,:,None]-v(a.transpose(0,2,1))[:,None,:]
def generate(rows,loc,ix,log):
    emb=np.load(loc/'embeddings.npz')
    tab=dict(zip(emb['keys'],floats(emb['vectors'])))
    out={'input':sim(views(np.stack([np.mean([tab[r['ids'][i]] for i in r['spans']['N']],0) for r in rows])))}
    grams=[ident.chars(r) for r in rows]
    vocab={s:i for i,s in enumerate(sorted(set.union(*grams)))}
    x=np.zeros((len(rows),len(vocab)))
    for j,g in enumerate(grams):x[j,[vocab[t] for t in g]]=1
    out['spell']=sim(unit(ident.views(x)))
    for i,(l,j,k) in enumerate([(28,0,'noun'),(28,3,'hs28'),(32,3,'hs32')]):
        v=views(floats(np.load(loc/f'main_hs{l:02d}.npy',mmap_mode='r')[ix,j]))
        out[k]=sim(v);out[k+'W']=sim(decor(v));out[k+'C']=sim(contrast(v))
        log(k,i+1,5)
    for suffix in ['','W','C']:
        out['mean'+suffix]=sum(out[t+suffix] for t in ['noun','hs28','hs32'])/3
    for key,v in list(out.items()):
        if key not in ['input','spell']:out[key+'D']=density(v)
    return out
def runs(a):return np.concatenate((a,a.transpose(0,2,1)))
def matrix(a):
    v=runs(a);n=v.shape[1];ix=np.arange(n)
    ranks=(v>=v[:,ix,ix,None]).sum(2)
    return ranks,v.argmax(2)
def details(rows,out,chosen):
    r,w=matrix(out['hs32']);new,best=matrix(out[chosen]);n=w.shape[1];tab=[]
    for d,(j,k) in enumerate([(0,3),(1,2),(3,0),(2,1)]):
        for i in range(n):
            q=rows[8*(i//2)+2*j+i%2]
            def name(h):return rows[8*(h//2)+2*k+h%2]
            a=name(i);t=name(int(w[d,i]));u=name(int(best[d,i]))
            need(q['taxon']==a['taxon'] and q['order']!=a['order'] and q['name']!=a['name'],'route')
            rank=int(r[d,i])
            tab.append(dict(route=d,case=q['case_id'],pair=q['pair'],panel=q['panel'],family=q['family'],noun=q['noun'],
                expected=a['noun'],old=t['noun'],new=u['noun'],oldrank=rank,rank=int(new[d,i]),
                group='first' if rank==1 else 'near' if rank<=5 else 'far',
                sibling=t['genus']==q['genus'] and t['taxon']!=q['taxon'],family_hit=t['family']==q['family'],
                same_color=t['gold']==q['gold'],wrong_new_same=u['gold']==q['gold'] and q['taxon']!=u['taxon'],
                new_sibling=u['genus']==q['genus'] and u['taxon']!=q['taxon']))
    return tab
def summarize(data):
    ret={}
    for tag in ['first','near','far']:
        m=[x for x in data if x['group']==tag]
        ret[tag]=dict(n=len(m),fixed=sum(x['rank']==1 for x in m),same_genus=sum(x['sibling'] for x in m),
             same_family=sum(x['family_hit'] for x in m),same_color=sum(x['same_color'] for x in m),
             largest=Counter((x['route'],x['old']) for x in m).most_common(1)[0][1] if m else 0)
    return ret
def measures(out,rows,clean,extra=None):
    same=np.array([r['panel']=='same' for r in rows[::8]])
    sub={'all':same|~same,'same':same,'diff':~same,'clean':clean,**(extra or {})}
    stats=[];result={k:ident.metrics(v) for k,v in out.items()}
    for g,m in sub.items():
        if not m.any():continue
        for k,z in result.items():
            stats.append(dict(group=g,method=k,n=int(m.sum()),top=int(np.sum(z['top1'][m])*8),
                five=int(np.sum(z['top5'][m])*8),all8=int(np.sum(z['all8'][m])),mate=int(np.sum(z['sibling'][m])*8),
                joint=int(np.sum(z['joint'][m])*2)))
    return stats
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('start',0,5)
    ix,rows,_=ident.info(q)
    save(D/'reserve.json',reserve())
    out=generate(rows,nat.D,ix,log)
    for k,h in [('input','mean'),('spell','chars'),('hs32','hs32'),('hs28','hs28')]:
        need(np.max(abs(out[k]-np.load(ident.D/'cos.npz')[h]))<1e-7,'replay '+k)
    np.savez(D/'scores.npz',**out);log('done',5,5)
def score(q,s,first):
    _,rows,clean=ident.info(q);pool=read(D/'reserve.json')
    out=dict(np.load(D/'scores.npz'));stats=measures(out,rows,clean)
    pick=min([a for a in stats if a['group']=='all'],key=lambda a:(-a['top']-8*a['all8'],-a['top'],a['method']))
    tab=details(rows,out,pick['method']);res=summarize(tab)
    need([res[x]['n'] for x in ['first','near','far']]==[507,423,430],'partition')
    main=[x for x in pool if x['stage']=='main']
    return dict(method=pick['method'],selected=pick,groups=res,main=len(main),newfamily=sum(x['newfamily'] for x in main),
        same=sum(x['panel']=='same' for x in main),families=len({x['plants'][0]['family'] for x in main}),
        old_subjects_only=True),tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
