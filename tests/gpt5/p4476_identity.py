"""Post-hoc distinction between pairing two names and finding one plant among all names."""
import p4476_forecast as fc
from p4476_forecast import (np,read,save,BASE,need,src,execute,file_sha,logger,lines,make,
   nat,b,loss,threadpool_limits,HUES,Counter,ci,re)
ROOT=BASE/'identity';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='cb62ea721c026533789c571578d53b2c450499c1b2c1bbc932d908dca30583fb'
RULE=('P4476 post hoc. 170 same-genus dyads (340 new natural subjects), no organ, include all failures. '
 'Use no labels for matching. Is a positive average difference inner product useful to find the same flower '
 'with one query? Compare Latin NP to English PN, reverse, and PN to NP both ways. Candidate pool entire 340. '
 'Use cosine after subtraction of mean per view on all other families (transductive candidates, no target '
 'pair needed for lookup after estimating mean; family membership given to center only; also full pool centering). '
 'Compare char 2/3/4-gram cosine, mean noun token input and hs0 noun last, hs12, hs28, hs32, hs40 end. '
 'No supervised fitting. Mark direction over sibling (ties fail), query top1/5 and median rank, both species '
 'and all four routes, joint assignment via sum of paired scores, vs score if reversed. Exclude pairs sharing '
 'any name subtoken or word trigram between Latin and common in a secondary subset. Same label subset required '
 'to separate role of reference color. Primary hs32 global centered, joint >=.65 and >=.05 over noun mean with '
 'lower>0, four-route retrieval top1 >=.50 on individual and >=.25 all 8 dyad, >=30 same genera, strictly '
 'prior to considering any weight experiment. Sensitivity layers descriptive only. 4000 genus resamples '
 'seed4475. CPU 900s disk 1GiB. No claims of blind transfer or that the model uses nearest neighbor.')
def design():
    return make(__file__,'identity','P4476 两物两别名可配对能否推出单物花色定位',
       '两物的相对差允许选择正确名称配对，但未必足以从全部近邻中找回单物。','固定末位第 32 层，整组跨名称反顺序，比较给定两者和全体候选。',
        RULE,fc.data(),dict(ref=REF,seed=4475),['p4476_natural.py','p4476_forecast.py'],False,
        [0,12,28,32,40],'Existing natural states, label-free matching. Descriptive.')
def prior():
    need(file_sha(BASE/'verification.json')==REF,'audit')
    b.prior(nat)
def chars(r):
    return set(t[i:i+l] for t in re.findall('[a-z]+',r['noun'].lower()) for l in [2,3,4] for i in range(len(t)+1-l))
def ids(r):return set(r['ids'][j] for j in r['spans']['N'])
def info(q):
    rows=q['cases'];use=np.array([i for i,r in enumerate(rows) if r['panel']!='organ'])
    rr=[rows[i] for i in use]
    clean=[]
    for j in range(0,len(rr),8):
        a,b,c,d=rr[j],rr[j+1],rr[j+4],rr[j+5]
        tokens=not (ids(a)|ids(b))&(ids(c)|ids(d))
        grams=not any(len(s)>=3 for s in (chars(a)|chars(b))&(chars(c)|chars(d)))
        clean.append(tokens and grams)
    return use,rr,np.array(clean)
def views(y):
    n=len(y)//8
    return y.reshape(n,4,2,-1).transpose(1,0,2,3).reshape(4,2*n,-1)
def unit(y):return y/np.maximum(1e-12,np.linalg.norm(y,axis=-1,keepdims=True))
def sims(y,family,method):
    v=views(y.astype(float))
    if method=='global':v-=v.mean(1,keepdims=True)
    if method=='leave':
        other=(family[:,None]!=family[None,:]).astype(float)
        other/=other.sum(1,keepdims=True)
        v=v-other@v
    v=unit(v)
    return v[:2]@v[[3,2]].transpose(0,2,1)
def features(use,rows):
    emb=np.load(nat.D/'embeddings.npz')
    table=dict(zip(emb['keys'],fc.floats(emb['vectors'])))
    by={s:j for j,s in enumerate(sorted(set.union(*(chars(r) for r in rows))))}
    z=np.zeros((len(rows),len(by)),np.float32)
    for j,r in enumerate(rows):
        for t in chars(r):z[j,by[t]]=1
    yield 'chars',z
    yield 'mean',np.stack([np.mean([table[r['ids'][i]] for i in r['spans']['N']],0) for r in rows])
    for l in [0,12,28,32,40]:
        raw=np.load(nat.D/f'main_hs{l:02d}.npy',mmap_mode='r')
        yield 'hs'+str(l),fc.floats(raw[use,0 if l==0 else 3])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('start',0,8);use,rows,clean=info(q)
    fam=np.repeat([r['family'] for r in rows[::8]],2)
    save(D/'subjects.json',dict(indices=use.tolist(),clean=clean.tolist(),names=[r['noun'] for r in rows]))
    data={}
    for j,(key,x) in enumerate(features(use,rows)):
        data[key]=sims(x,fam,'raw' if key=='chars' else 'global')
        if key=='hs32':data[key+'_leave']=sims(x,fam,'leave')
        log(key,j+1,8)
    np.savez(D/'cos.npz',**data);log('done',8,8)
def metrics(arr):
    v=np.concatenate([arr,arr.transpose(0,2,1)])
    n=len(v[0]);i=np.arange(n)
    diag=v[:,i,i];alt=v[:,i,i^1]
    ranks=(v>=diag[:,:,None]).sum(2)
    def group(x):return x.reshape(4,-1,2).transpose(1,0,2)
    rank=group(ranks)
    pair=group(diag-alt).sum(2)[:,:2]>0
    return dict(joint=pair.mean(1),sibling=group(diag>alt).mean((1,2)),top1=(rank==1).mean((1,2)),
        top5=(rank<=5).mean((1,2)),all8=(rank==1).all((1,2)).astype(float),ranks=rank)
def score(q,s,first):
    _,rows,clean=info(q);same=np.array([r['panel']=='same' for r in rows[::8]])
    judge={k:metrics(v) for k,v in np.load(D/'cos.npz').items()}
    rep={};stats=[];tab=[]
    for key,vals in judge.items():
        for j,r in enumerate(rows[::8]):
            tab.append(dict(method=key,pair=r['pair'],genus=r['genus'],panel=r['panel'],clean=bool(clean[j]),
                names=[rows[8*j+k]['noun'] for k in [0,1,4,5]],ranks=vals['ranks'][j].tolist(),joint=float(vals['joint'][j])))
    for group,m in [('all',same|~same),('same',same),('diff',~same),('clean',clean),('same_clean',same&clean)]:
        if not m.any():continue
        result=rep[group]={};n=int(m.sum())
        for k,v in judge.items():
            a=result[k]=dict(n=n,median_rank=float(np.median(v['ranks'][m])))
            for tag in ['joint','sibling','top1','top5','all8']:
                a[tag]=ci(v[tag][m],np.arange(n))
                a[tag+'_n']=int(round(a[tag][0]*n*dict(joint=2,all8=1).get(tag,8)))
            a['gain']=ci((v['joint']-judge['mean']['joint'])[m],np.arange(n))
            a['paired']=bool(n>=30 and a['joint'][0]>=.65 and a['gain'][0]>=.05 and a['gain'][1]>0)
            a['retrieval']=bool(n>=30 and a['top1'][0]>=.50 and a['all8'][0]>=.25)
            stats.append(dict(group=group,method=k,n=n,median=a['median_rank'],joint=a['joint'][0],gain=a['gain'][0],
                low=a['gain'][1],high=a['gain'][2],sibling=a['sibling'][0],top1=a['top1'][0],top5=a['top5'][0],all8=a['all8_n']))
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
