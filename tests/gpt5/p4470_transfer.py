"""Frozen P4470 post-baseline replication. No new filter based on intervention outcome."""
import json
import p4470_natural as n,p4470_focus as f,p4470_heads as h,p4470_cuda as engine
from p4470_heads import (np,BASE,need,read,save,src,execute,HERE,file_sha,b,g,f64,threadpool_limits,validate_plan)
ROOT=BASE/'transfer';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='4166f6c950324f6ecc80756b90d05f7e6c8a39e3cb2dbe7c252893253793de34'
RULE=('Natural P4470 protocol family and gates maintained. Actual inputs only main, first AND completed '
 'correct on both sides and different answers. Condition on competence, not coverage. No retraining or '
 'choosing via new results. Same 64 arms across new/old families and organ intervention. Target H6 '
 'within B28 G1 evaluated against H5,7,8,9. By both orderings require beta>=.05 and 95% lower '
 'of gap vs other heads >0, bootstrap 4000 on source species pairs. Full positivity >=.50 donor '
 'first, >=20 pairs. Also test preregistered G1 both windows, same conditions as P4470 heads, '
 'mean of single and omission vs all seven alternatives. Prefix queries at answer endpoint. '
 'Scope intervention switches noun in species and part in organ, others identical nonself. '
 'Early-only, mid-only, single layer and leave-one-out, K vs V; compare H6 reset via 9998. '
 'Report both-name stable cases and by alias. No biological extrapolation to ripe peel. '
 'Only first token effects. CUDA BF16 2400s, 5GiB disk, GPU12GiB RAM9GiB.')
def data():
    q=read(n.D/'questions.json')
    tab=[json.loads(v) for v in (n.D/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    rows=[]
    for i,(x,v) in enumerate(zip(q['cases'],tab,strict=True)):
        need(x['case_id']==v['case_id'],'source')
        if x['stage']=='main' and v['strict'] and tab[i^1]['strict'] and v['word']!=tab[i^1]['word']:
            rows.append(dict(**x,gold=v['word'],strict=True,source=v['source']))
    need(len(rows)>0 and len(rows)%2==0 and all(x['pair']==rows[i^1]['pair'] for i,x in enumerate(rows)),'strict')
    q['cases']=rows
    return q
def design():
    q=data()
    s=dict(arms=f.grid(True)[0],source=file_sha(n.D/'index.json'),plan=REF,seed=4440)
    plan,_,_=h.make(__file__,['p4470_focus.py','p4470_natural.py','p4470_rank.py','p4470_cuda.py'],'P4470 跨科、别名与换部位检验 B28/H6 及 B34 第9998单元',
        'B28 第6查询头对未进入旧主体样本的科仍有独立于同组其他头的颜色效应。',RULE,'transfer',q,s)
    plan['dataset']['exposure']='Conditioned only on frozen natural gates. Separate P4470 new and seen USDA families and NCSU organ cases.'
    plan['family_ids']=['plant-4470-modal-flower','plant-alias-organ']
    validate_plan(plan)
    return plan,q,s
def prior():
    b.prior(n)
    need(read(n.PF)['plan_sha256']==REF and read(n.D/'conclusion.json')['pass_new'],'new panel')
class Verify(f.Pathway):
    def inputs(self,net,old,t,log):
        self.old=old
        self.orig=np.array([x['source'] for x in self.rows])
        pref=np.load(n.D/'main_prefix.npy',mmap_mode='r')
        self.prev=t.from_numpy(pref[self.orig,-1]).view(t.bfloat16).cuda()
        self.meta=[old.inputs(net,self.rows[i:i+8])[1:3] for i in range(0,len(self.rows),8)]
        return list(t.from_numpy(pref[self.orig]).view(t.bfloat16).cuda().split(8)),self.meta
    def start(self,t,l,layer):
        super().start(t,l,layer)
        self.expected=[]
    def context(self,t,l,j,raw,Q,K,V,mask):
        super().context(t,l,j,raw,Q,K,V,mask)
        mix=raw[self.flip];mix[:,-1]=self.prev[8*j:8*j+8]
        self.expected.append(self.old.apply(self.layer,mix,*self.meta[j])[:,-1].clone())
    def end(self,t,l,out,old):
        super().end(t,l,out,old)
        self.prev=t.cat(self.expected)
        need(t.equal(self.prev,out[:,1]),'crossed prefix')
        hs=np.load(n.D/f'main_hs{l+1:02d}.npy',mmap_mode='r')
        need(np.array_equal(old.bits(out[:,0]),hs[self.orig,3]),'natural')
def run(q,s):
    names,key,val=f.grid(True)
    rows=q['cases'];pad=(-len(rows))%8
    rows=rows+rows[:2]*(pad//2)
    E=Verify(rows,new=True)
    engine.run(dict(**{k:v for k,v in q.items() if k!='cases'},cases=rows),D,key,val,{},extra=E,inputs=E.inputs)
def window(d,mask,ids,orders,i):
    def get(tag):
        only=np.stack([d[:,i(tag+'_only'+str(k))] for k in range(8)],1)
        loss=np.stack([d[:,i(tag)]-d[:,i(tag+'_except'+str(k))] for k in range(8)],1)
        avg=(only+loss)*.5
        X=np.column_stack([only[:,1],loss[:,1],avg[:,1]-np.delete(avg,1,1).mean(1)])
        result={}
        for label,z in [('all',mask),('NP',mask&orders['NP']),('PN',mask&orders['PN'])]:
            if z.sum()<2:continue
            keys,inv=np.unique(ids[z],return_inverse=True)
            mat=np.zeros((len(keys),4));ref=d[z,1]
            np.add.at(mat,inv,np.column_stack([X[z],ref])*ref[:,None])
            draws=np.random.default_rng(4470).multinomial(len(keys),np.full(len(keys),1/len(keys)),4000)@mat
            if not (draws[:,-1]>0).all():continue
            beta=h.project(X[z],ref)
            lo,hi=np.quantile(draws[:,:3]/draws[:,-1:],[.025,.975],axis=0)
            result[label]=dict(beta=beta.tolist(),lo=lo.tolist(),hi=hi.tolist())
        return result
    return {k:get(k) for k in ('early','mid')}
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];names=s['arms'];i=names.index;N=len(rows)
    y=np.array([x['gold'] for x in rows]);goal=y[np.arange(N)^1]
    raw=np.load(D/'scores.npy')[:N]
    orig=np.array([x['source'] for x in rows])
    need(np.array_equal(raw[:,0],np.load(n.D/'main_base.npz')['scores'][orig]),'source logits')
    pred=b.color(raw.reshape(-1,16),q).reshape(N,-1)
    need(np.array_equal(pred[:,0],y),'natural')
    d=h.margin(raw,y,goal)
    z=f64(np.load(D/'z.npy')[:N]);z-=z[:,:1].copy()
    def key(field):return np.array([v[field] for v in rows])
    panel=key('panel');ids=key('pair')
    orders={k:key('order')==k for k in ['NP','PN']};orders['pairid']=ids
    report={};stats=[]
    for label in ['new','known','organ']:
        mask=panel==label
        if not mask.any():continue
        T=f.heads_eval(d,d[:,1],mask,names,orders)
        T['windows']=window(d,mask,ids,orders,i)
        T['full_gate']=bool((pred[mask,1]==goal[mask]).mean()>=.5 and len(set(ids[mask]))>=20)
        T['H6']=T['full_gate'] and T['passed']
        T['G1']=T['full_gate'] and all('all' in w and w['all']['beta'][2]>.05 and w['all']['lo'][2]>0 and
            all(k in w and min(w[k]['beta'][:2])>=.05 and min(w[k]['lo'][:2])>0 for k in ['NP','PN']) for w in T['windows'].values())
        report[label]=T
        # A dual-name cell must agree on order, target and direction, not just appear in the same species.
        lookup={(v['pair'],v['name'],v['order'],j%2,v['gold'],int(goal[j])):j for j,v in enumerate(rows)}
        dual=np.array([lookup.get((v['pair'],'scientific',v['order'],j%2,v['gold'],int(goal[j])),-1)
                        if v['name']=='common' else -1 for j,v in enumerate(rows)])
        L=np.flatnonzero(mask&(dual>=0));R=dual[L]
        report[label]['aliases']=dict(pairs=len(set(ids[L])),directions=len(L),joint={name:int(((pred[L,j]==goal[L])&(pred[R,j]==goal[R])).sum()) for j,name in enumerate(names[:32])})
        for group,sub in [('all',mask),('common',mask&(key('name')=='common')),('scientific',mask&(key('name')=='scientific')),
            ('NP',mask&orders['NP']),('PN',mask&orders['PN']),('same_genus',mask&(key('genus')==key('genus')[np.arange(N)^1]))]:
            if not sub.any() or not d[sub,1].any():continue
            delta=h.project(d[sub],d[sub,1])
            dz=h.project(z[sub],z[sub,1]) if z[sub,1].any() else np.zeros(len(names))
            for j,arm in enumerate(names):
                got=pred[:,j]==goal
                stats.append(dict(panel=label,group=group,arm=arm,n=int(sub.sum()),pairs=len(set(ids[sub])),
                     hit=int(got[sub].sum()),bilateral=int((sub[::2]&got[::2]&got[1::2]).sum()),
                     retain=int((pred[sub,j]==y[sub]).sum()),beta=float(delta[j]),unit=float(dz[j]) if z[sub,1].any() else None))
    table=[dict(case_id=v['case_id'],source=v['source'],panel=v['panel'],alias=v['name'],pair=v['pair'],order=v['order'],
        original=int(y[k]),target=int(goal[k]),first=pred[k].tolist(),changes=d[k].tolist(),unit=z[k].tolist()) for k,v in enumerate(rows)]
    return report,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,5)
