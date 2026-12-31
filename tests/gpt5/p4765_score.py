"""P4765. Frozen families and rival token ranks. Native Up decomposition kept separate from ablations."""
from p4765_match import *
from functools import lru_cache
N=6232
@lru_cache(24)
def weights(n):
    return np.random.default_rng(4765).multinomial(n,[1/n]*n,size=4000)/n
def estimates(data,blocks):
    if not len(blocks):return {}
    cols=[k for k,v in data.items() if np.isfinite(v).all()]
    c,j=np.unique(blocks,return_inverse=True);n=len(c)
    a=np.stack([np.bincount(j,weights=data[k])/np.bincount(j)for k in cols],1)
    out=weights(n)@a if n<=512 else None
    if out is None:
        gen=np.random.default_rng(4765)
        out=np.concatenate([(gen.multinomial(n,[1/n]*n,100)/n)@a for _ in range(40)])
    m=np.stack([a.mean(0),*np.percentile(out,[2.5,97.5],axis=0)],1)
    return {k:v.tolist()for k,v in zip(cols,m)}
def fmt(interval):return '%.5f [%.5f, %.5f]'%tuple(interval)
def positive(x):return x[1]>0
def negative(x):return x[2]<0
def sign(x):return int(positive(x))-int(negative(x))
class Atlas:
    def __init__(self,k):
        self.k=k;self.q=k=='qwen';self.d=d=R/k
        self.rows=rows=read(R/'rows.json')
        self.doc=m=read(R/f'{k}.json')
        self.tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
        self.arms=m['arms'];self.ix=self.arms.index
        self.nat=dict(np.load(d/'natural.npz'));self.p=self.nat['prob'].astype(float)
        self.f=f=dict(np.load(d/'scores.npz'));self.win=w=f['ids'][:,:,0];self.base=w[:,0];self.runner=f['ids'][:,0,1]
        self.good=np.ones(N,bool);self.good[np.asarray(read(d/'audit.json')['topChanges'],int)]=False
        self.ref=np.asarray(m['ref']);self.alt=np.asarray(m['literal']);self.hit=hit=(w==self.ref[:,None])
        self.pairs={}
        for name,ab in read(d/'freeze.json')['pairs'].items():
            z=np.asarray(ab,int).reshape(-1,2);self.pairs[name]=z[self.good[z].all(1)]
        self.task=np.asarray([r['task']for r in rows])
        self.cl=np.asarray([r.get('cluster',r['family'])for r in rows])
        self.frame=np.asarray([r.get('frame',-1)for r in rows])
        self.order=np.asarray([r.get('order',-1)for r in rows])
        self.role=np.asarray([r.get('role','') for r in rows])
        lp=f['lp'].astype(float);ref=f['ref'].astype(float);alt=f['literal'].astype(float)
        self.copy=c=np.where((self.role=='Copy')[:,None],ref,alt)
        self.margin=h=ref-alt
        gap=lp-f['alt'].astype(float);ent=f['entropy'].astype(float)
        self.m=v={}
        for key,y in [('top',lp),('ref',ref),('gap',gap),('entropy',ent),('margin',h),('copy',c),('hit',hit.astype(float)),('choice',(h>0).astype(float))]:
            for j,name in [(0,''),(3,'Ctrl')]:
                v[key+name]=y[:,2]-y[:,j]
        for a in self.arms[4:]:
            i=self.ix(a);v[a]=lp[:,i]-lp[:,0]
        if self.q:
            def delta(a,b):return lp[:,self.ix(a)]-lp[:,self.ix(b)]
            v.update(damage=delta('clean','both'),specific=delta('bothCtrl','both'),upGain=delta('up','both'),
                upCtrl=delta('up','ctrlUp'),upGate=delta('up','gate'),headGain=delta('headUp','heads'),mlpGain=delta('mlpUp','mlps'))
        self.units=units={};self.raw={}
        for j,ids in m['target'].items():
            self.raw[j]=arr=dict(np.load(d/f'B{j}.npz'))
            for a,uid in enumerate(ids):
                units[f'B{j}/U{uid}']={name:arr[name][0,:,a]for name in ('z','up','gate')}
    @lru_cache(None)
    def token(self,i):return self.tk.decode([int(i)],skip_special_tokens=False)
    def panel(self,u,blocks=None,unit=False):
        if not len(u):return {'n':0}
        blocks=self.cl[u] if blocks is None else blocks
        if self.task[u[0]]=='natural' and len(u)>512:
            keys=['entropy','gap','ref','hit','top','entropyCtrl','gapCtrl','topCtrl','refCtrl']
            est=estimates({a:self.m[a][u]for a in keys},blocks)
        else:est=estimates({k:v[u]for k,v in self.m.items()if self.task[u[0]]!='natural'or not k.startswith('choice')},blocks)
        out=dict(n=len(u),units=len(set(blocks)),ci=est,meanP=float(self.p[u].mean()),arms={})
        if unit:
            out['native']={key:{q:[float(x[u].mean()),int((x[u]>0).sum())]for q,x in vals.items()}for key,vals in self.units.items()}
        for j,a in enumerate(self.arms):
            pick=self.win[u,j];w=self.base[u];ref=self.ref[u];r=self.runner[u]
            orig=ref==w;new=pick==ref
            rank=self.f['rank'][u,j];rr=self.f['rank'][u,0]
            rec=dict(hits=int(new.sum()),gained=int((new&~orig).sum()),lost=int((~new&orig).sum()),flip=int((pick!=w).sum()),
                     second=int((pick==r).sum()),third=int(((pick!=w)&(pick!=r)).sum()),top5=int((rank<=5).sum()),
                     rankBetter=int((rank<rr).sum()),rankWorse=int((rank>rr).sum()),mrr=float((1./rank).mean()),
                     origSecondMedian=float(np.median(self.f['runnerRank'][u,j])),entropy=float(self.f['entropy'][u,j].mean()),kl=float(self.f['kl'][u,j].mean()),
                     leading=[[int(v),self.token(v),int(n)]for v,n in Counter(pick).most_common(5)])
            if self.task[u[0]]!='natural':
                rec.update(choice=int((self.margin[u,j]>0).sum()),other=int((pick==self.alt[u]).sum()),format=int(sum(self.token(x).strip()in (':','a','"',"'","",'.','-')for x in pick)))
            if self.q:
                damage=self.win[u,self.ix('both')]!=w
                rec.update(rescued=int((damage&(pick==w)).sum()),harmed=int((~damage&(pick!=w)).sum()))
            out['arms'][a]=rec
        return out
    def paired(self,name):
        x,y=self.pairs[name].T
        if not len(x):return dict(n=0,eligible=False)
        blocks=self.cl[x] if name!='natural'else np.arange(len(x))
        keys=['top','topCtrl','ref','refCtrl','hit','hitCtrl','gap','gapCtrl','entropy','entropyCtrl','copy','copyCtrl','margin','marginCtrl']
        delta=estimates({k:self.m[k][x]-self.m[k][y]for k in keys},blocks)
        return dict(n=len(x),units=len(set(blocks)),eligible=name not in ('word','color') and len(set(blocks))>=50,
            gap=float(np.mean(abs(self.p[x]-self.p[y]))),maxGap=float(np.max(abs(self.p[x]-self.p[y]))),
            first=self.panel(x,blocks),second=self.panel(y,blocks),difference=delta,
            top=[[int(v),self.token(v),int(n)]for v,n in Counter(self.base[x]).most_common(8)])
    def qwen(self):
        srcv=dict(np.load(self.d/'sources.npz'));scale=srcv.pop('B34_scale')
        comp={k:v*scale for k,v in srcv.items()}
        z=self.raw['34'];w=z['up'][0]
        full=sum(x for a,x in comp.items()if a.endswith(('mlp','attention','entry')))
        err=float(np.max(abs(full-w)));assert err<.003
        out=dict(maxError=err,sources={})
        for task in ['natural','color','word']:
            u=np.flatnonzero(self.good&(self.task==task)&self.hit[:,0])
            out['sources'][task]=results={'n':len(u)}
            for j,name in enumerate(self.units):
                def describe(v):
                    return dict(positive=int((v>0).sum()),negative=int((v<0).sum()),avg=float(v.mean()),magnitude=float(abs(v).mean()))
                a=w[u,j]
                item=results[name]=dict(base=describe(a),components={},interventions={})
                for k,x in comp.items():
                    y=x[u,j];item['components'][k]=dict(**describe(y),directSignLoss=int(((a-y)*a<0).sum()))
                for arm in ['heads','headsCtrl','mlps','mlpsCtrl','both','bothCtrl']:
                    b=z['up'][self.ix(arm),u,j]
                    item['interventions'][arm]=dict(upFlip=int((b*a<0).sum()),toNegative=int(((b<0)&(a>0)).sum()),
                      toPositive=int(((b>0)&(a<0)).sum()),absChange=float(abs(b-a).mean()),gateFlip=int((z['gate'][0,u,j]*z['gate'][self.ix(arm),u,j]<0).sum()))
        return out
    def report(self):
        full={};pairs={n:self.paired(n)for n in self.pairs}
        for task in ['natural','color','word']:
            mask=self.good&(self.task==task)
            full[task]=self.panel(np.flatnonzero(mask),unit=True)
            if task=='natural':continue
            for correct in (True,False):
                full[task+str(int(correct))]=self.panel(np.flatnonzero(mask&(self.hit[:,0]==correct)))
        for fi in range(3):
            for role in ['Copy','Synonym','all']:
                mask=self.good&(self.frame==fi)
                if role!='all':mask&=self.role==role
                full[role+str(fi)]=self.panel(np.flatnonzero(mask),unit=role!='all')
            for seq in range(2):full[f'frame{fi}order{seq}']=self.panel(np.flatnonzero(self.good&(self.frame==fi)&(self.order==seq)))
        r=dict(model=self.k,pairs=pairs,full=full,verdict={})
        if self.q:
            r['projection']=self.qwen();h=full['color1'];g=h['arms']['up']
            r['verdict']['qualifiedUp']=bool(h['units']>=50 and all(positive(h['ci'][k])for k in ('damage','specific','upGain','upCtrl','upGate'))and g['rescued']>g['harmed'])
        elif self.k=='glm':
            p=pairs['natural']
            for side in ['first','second']:
                r['verdict'][side]=p['eligible']and all(negative(p[side]['ci'][k])for k in ('entropy','entropyCtrl'))and all(positive(p[side]['ci'][k])for k in ('gap','gapCtrl'))
        else:
            p=pairs['wordRole']
            task=[sign(full['all'+str(i)]['ci']['margin'])for i in range(3)]
            r['verdict']['instruction']=p['eligible'] and abs(sum(sign(p['difference'][k])for k in ('copy','copyCtrl')))==2 and len({np.sign(full['all'+str(i)]['ci']['margin'][0])for i in range(3)})==1
            r['directionCI']=task
        print(self.k,{k:v['n']for k,v in pairs.items()},r['verdict'],flush=True)
        write(R/f'{self.k}_report.json',r)
        return r
    def case(self,i):
        record=dict(row=i,model=self.k,case=self.rows[i],seq=self.doc['seq'][i],ref=int(self.ref[i]),rival=int(self.alt[i]),
           eligible=bool(self.good[i]),first=int(self.base[i]),second=int(self.runner[i]),prob=float(self.p[i]),arms={})
        for j,a in enumerate(self.arms):
            tid=self.win[i,j]
            record['arms'][a]=[int(tid),self.token(tid),*[float(self.f[f][i,j])if np.isfinite(self.f[f][i,j])else None for f in ['lp','alt','ref','literal','rank','runnerRank','entropy','kl']]]
        return record
if __name__=='__main__':
    if len(sys.argv)>1:Atlas(sys.argv[1]).report()
    else:
        with (R/'case_results.jsonl').open('w',encoding='utf8')as o:
            results={}
            for k in MODELS:
                t=Atlas(k);results[k]=t.report()
                for i in range(N):o.write(json.dumps(t.case(i),ensure_ascii=False,allow_nan=False)+'\n')
            write(R/'conclusion.json',results)
