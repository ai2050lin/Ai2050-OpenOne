"""P4764 held panels. All pairing originates in a pre-intervention natural-only seal."""
from p4764_match import *
from functools import lru_cache
titles={'agree':'同配色换角色','conflict':'异配色等答案换角色','switch':'同句冲突换角色','distractor':'固定物色换标签','tagVsPlain':'标签与无标签','word':'The word is','answer':'The answer is','response':'Response:','instruction':'同尾换指令','frame':'同指令换句尾','prefix':'Text / Note'}
primary={'qwen':'conflict','llama':'instruction','glm':'prefix'}
@lru_cache(24)
def weights(n):return np.random.default_rng(4764).multinomial(n,np.ones(n)/n,4000)/n
def estimate(table,units):
    if not len(units):return {}
    _,codes=np.unique(units,return_inverse=True)
    n=int(codes.max())+1
    factors=np.bincount(codes)
    valid=[a for a in table if np.isfinite(table[a]).all()]
    if not valid:return {}
    x=np.stack([np.bincount(codes,weights=table[a])/factors for a in valid],1)
    means=x.mean(0)
    lo,hi=np.percentile(weights(n)@x,[2.5,97.5],axis=0)
    return {a:list(map(float,z))for a,z in zip(valid,zip(means,lo,hi))}
def ci(x):return '%.5f [%.5f, %.5f]'%tuple(x)
class Run:
    def __init__(self,k):
        self.k=k;self.q=k=='qwen'
        self.d=d=R/k;self.doc=doc=read(R/f'{k}.json');self.A=A=doc['arms'];self.ix=A.index
        self.rows=rows=read(R/'rows.json')
        self.ids=np.asarray([r['family']for r in rows]);self.blocks=np.asarray([r.get('cl',r['family']) for r in rows])
        self.ref=ref=np.asarray(doc['ref']);self.lit=np.asarray(doc['literal'])
        self.tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
        self.lock=read(d/'freeze.json')
        self.nat=np.load(d/'natural.npz');self.p=self.nat['prob'].astype(float)
        self.scr=f=dict(np.load(d/'scores.npz'))
        self.win=w=f['ids'][:,:,0];self.orig=w[:,0]
        self.good=~np.isin(self.ids,self.ids[np.array(read(d/'audit.json')['topChanges'],int)])
        self.idx={a:np.flatnonzero(np.array([r['task']==a for r in rows])&self.good)for a in set(r['task']for r in rows)}
        self.validPairs={}
        for a,v in self.lock['pairs'].items():
            uv=np.asarray(v,int).reshape(-1,2)
            self.validPairs[a]=uv[self.good[uv].all(1)]
        self.z=np.concatenate([np.load(d/f'B{j}.npz')['z']for j in sorted(doc['target'],key=int)],2).astype(float)
        self.names=[f'B{j}/U{u}'for j in sorted(doc['target'],key=int)for u in doc['target'][j]]
        lp={a:f['lp'][:,i].astype(float)for i,a in enumerate(A)}
        refp=f['ref'].astype(float);literal=f['literal'].astype(float)
        def accuracy(i):return np.where(ref<0,np.nan,(w[:,i]==ref).astype(float))
        self.measures=stat={a:lp['clean']-lp[a]for a in A}
        stat.update(effect=lp['ctrl']-lp['off'],entropy=f['entropy'][:,2]-f['entropy'][:,0],
          entropyCtrl=f['entropy'][:,2]-f['entropy'][:,3],refGain=refp[:,2]-refp[:,0],
          refCtrl=refp[:,2]-refp[:,3],accGain=accuracy(2)-accuracy(0),accCtrl=accuracy(2)-accuracy(3),
          literalGain=literal[:,2]-literal[:,0],literalCtrl=literal[:,2]-literal[:,3],
          articleGain=(w[:,2]==264).astype(float)-(w[:,0]==264).astype(float))
        if self.q:
            stat.update(damageVsControl=lp['bothCtrl']-lp['both'],upGain=lp['up']-lp['both'],gateGain=lp['gate']-lp['both'],
                upVsCtrl=lp['up']-lp['ctrlUp'],upVsGate=lp['up']-lp['gate'],restoreGain=lp['restore']-lp['both'],
                restoreVsCtrl=lp['restore']-lp['alt'],headRescue=lp['headUp']-lp['heads'],mlpRescue=lp['mlpUp']-lp['mlps'],
                dz=abs(self.z[A.index('both')]-self.z[0]).mean(1),upAcc=accuracy(A.index('up'))-accuracy(A.index('both')),
                upRef=refp[:,A.index('up')]-refp[:,A.index('both')])
    @lru_cache(None)
    def token(self,i):return self.tk.decode([int(i)],skip_special_tokens=False)
    def arms(self,u):
        rec={};w=self.win;ref=self.ref;l=self.lit
        if not len(u):return rec
        for a,b in enumerate(self.A):
            valid=u[ref[u]>=0];lit=u[l[u]>=0]
            hit=ref[valid]==w[valid,a];base=ref[valid]==w[valid,0]
            r=dict(flips=int((w[u,a]!=w[u,0]).sum()),kl=float(self.scr['kl'][u,a].mean()),entropy=float(self.scr['entropy'][u,a].mean()),
                    most=[[int(t),self.token(t),int(n)]for t,n in collections.Counter(w[u,a]).most_common(4)])
            if self.k=='llama':r.update(article=int((w[u,a]==264).sum()))
            if len(valid):r.update(referenceRows=len(valid),hits=int(hit.sum()),lost=int((base&~hit).sum()),gained=int((hit&~base).sum()))
            if len(lit):r.update(literalRows=len(lit),literal=int((w[lit,a]==l[lit]).sum()))
            if self.q:
                bad=w[u,self.ix('both')]!=w[u,0];restored=w[u,a]==w[u,0]
                r.update(recover=int((bad&restored).sum()),hurt=int((~bad&~restored).sum()))
            rec[b]=r
        return rec
    def panel(self,u,arms=True):
        if not len(u):return dict(n=0)
        t=estimate({a:x[u]for a,x in self.measures.items()},self.blocks[u])
        v=dict(n=len(u),blocks=len(set(self.blocks[u])),families=len(set(self.ids[u])),ci=t,meanP=float(self.p[u].mean()),
          units={key:float(x) for key,x in zip(self.names,self.z[0,u].mean(0))})
        if arms:v['arms']=self.arms(u)
        if self.q:
            v['upPass']=all(t[a][1]>0 for a in ('both','damageVsControl','dz','upGain','upVsCtrl','upVsGate'))
        return v
    def pair(self,uv):
        if not len(uv):return dict(n=0,eligible=False)
        u,v=uv.T;gap=self.p[u]-self.p[v]
        t=self.measures
        return dict(n=len(u),eligible=len(u)>=50,blocks=len(set(self.blocks[u])),avgGap=float(abs(gap).mean()),maxGap=float(abs(gap).max()),
            signedGap=float(gap.mean()),first=self.panel(u),second=self.panel(v),
            mean=estimate({a:(x[u]+x[v])/2 for a,x in t.items()},self.blocks[u]),
            difference=estimate({a:x[u]-x[v]for a,x in t.items()},self.blocks[u]))
    def panels(self):
        sets=dict(self.idx)
        for cmd in ['Copy','Define']:
            for t in range(3):sets[cmd+str(t)]=np.array([i for i in self.idx[cmd]if self.rows[i]['template']==t])
        for a in ['object','label']:
            for c in [0,1]:sets[a+str(c)]=np.array([i for i in self.idx[a]if int(self.rows[i]['setting']!=0)==c])
        for c in [0,1]:sets['implicit'+str(c)]=np.array([i for i,j,g in self.lock['baselineAgreement'] if g==c and self.good[i]],int)
        return sets
    def report(self):
        ps={a:self.pair(v)for a,v in self.validPairs.items()};main=ps[primary[self.k]]
        result=dict(model=self.k,primary=primary[self.k],pairs=ps,full={a:self.panel(u)for a,u in self.panels().items()})
        if main['eligible']:
            if self.q:result['up']=main['first']['upPass'];result['role']=np.prod(main['difference']['upGain'][1:])>0
            if self.k=='llama':result['instruction']=np.prod(main['difference']['literalCtrl'][1:])>0
            if self.k=='glm':
                t=main['mean'];result['focus']=all(t[a][2]<0 for a in ('entropy','entropyCtrl'))
                result['correct']=all(t[a][1]>0 for a in ('accGain','refGain'))
        result={a:(bool(v)if isinstance(v,np.bool_)else v)for a,v in result.items()}
        print(self.k,[(a,p['n'])for a,p in ps.items()],{a:x for a,x in result.items()if isinstance(x,bool)},flush=True)
        write(R/f'{self.k}_report.json',result);return result
    def cases(self,out):
        def number(v):return float(v) if np.isfinite(v)else None
        for i,r in enumerate(self.rows):
            rec=dict(model=self.k,row=i,case=r,seq=self.doc['seq'][i],reference=int(self.ref[i]),literal=int(self.lit[i]),eligible=bool(self.good[i]),arms={})
            for j,a in enumerate(self.A):
                tid=int(self.win[i,j])
                rec['arms'][a]=[tid,self.token(tid),*[number(self.scr[k][i,j])for k in ['lp','ref','literal','entropy','kl']]]
            out.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    if len(sys.argv)>1:Run(sys.argv[1]).report()
    else:
        allresults={}
        with (R/'case_results.jsonl').open('w',encoding='utf8')as o:
            for k in MODELS:
                t=Run(k);allresults[k]=t.report();t.cases(o)
        write(R/'conclusion.json',allresults)
