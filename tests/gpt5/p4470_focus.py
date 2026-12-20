"""Conditional single-head interventions, V input coordinates and U9998 branches."""
import p4470_heads as h,p4470_rank as r,p4470_cuda as engine
from p4470_heads import (np,need,BASE,HERE,read,save,b,src,execute,f64,g,a,file_sha,parent,threadpool_limits)
ROOT=BASE/'focus';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='665fea49cbdbf1702c8cb258c48530b8ee7236934f1e731b9254236f096663d7'
WINDOW=[k for k in h.ARM if k.startswith(('early_','mid_'))]
def grid(new):
    active={k:h.ARM[k] for k in ['base','all','g1','first9','layer28','layer30']}
    active['early']={l:h.ALL for l in h.EARLY};active['mid']={l:h.ALL for l in h.MID}
    for j in h.G1:active['h'+str(j)]={28:[j]}
    for j in h.G1:active['less'+str(j)]={28:[k for k in h.G1 if k!=j]}
    for nm in ['key','value','cue','cueV','rest']:active[nm]={28:[6]}
    active['B30H6']={30:[6]}
    active['g1_less']={l:([5,7,8,9] if l==28 else h.G1) for l in h.BL}
    active['nine_less']={l:([x for x in h.ALL if x!=6] if l==28 else h.ALL) for l in h.BL}
    for name,bg in [('reset28','layer28'),('reset6','h6'),('transfer6','base'),('multi6','h6'),('fullcue','all'),('fullrest','all')]:
        active[name]=active[bg]
    active['multi6']=h.ARM['head6']
    if new:active.update({k:h.ARM[k] for k in WINDOW})
    else:
        for key in ['vi','vo','up','lu']:
            for meth in ['p1','p8','p32','p512','w32','r32','full','less32']:
                active[key+'_'+meth]={}
    names=list(active)
    need(len(names)==64 and names.index('h6')==9,'arms')
    key=h.flag(active);val=key.copy()
    key[:,[names.index(k) for k in ['value','cueV']]]=False
    val[:,names.index('key')]=False
    return names,key,val
RULE=('P4470 old data, select layer 28 and head 6 from marginal train-family effects, no intersection result '
 'previously observed. 5 individual heads and 5 leave-one-out arms within B28/G1, B30 and nine-block '
 'background. Same fixed query K only, V only, only changed tokens of interest and complement. '
 'Reset native B34 U9998 by restoring both g and u. Transfer g,u under base to test conditional path. '
 'Train-only fixed native coordinate lists. Apply partial V changes at noun for H6 only, either input '
 'contributions calculated in FP32 before BF16 or V output coordinates. Up projection for U9998 only '
 'with own gate fixed, full or B28/G1 as source. Compare 1,8,32,512, absolute weight and random32, '
 'full native endpoints and complements. Budget capped at native dimension. Absolute-weight order for V '
 'uses effective w_up W_O (W_V for input). Test fold aggregate beta against full. H6 gate >=.05 and '
 'paired lower difference vs mean other four >0 by order; report loss on omission separately. Sparse '
 'screen descriptive only, >=.5 of full pathway on both orders and ahead of both controls; nonpositive '
 'reference cannot pass. No first-token effect implies editing. BF16 CUDA 2400s GPU12GiB RAM9GiB disk5GiB.')
def design():
    _,q,s=h.design();names,key,val=grid(False)
    s=dict(folds=s['folds'],arms=names,ranks=REF,seed=4440)
    return h.make(__file__,['p4470_cuda.py','p4470_rank.py'],'P4470 单层单查询头交点与值、上投影原生坐标因果检验',
        'B28 第6头可转移颜色分差，减去该头响应下降。',RULE,'focus',q,s)
def prior():
    b.prior(r)
    need(file_sha(r.D/'index.json')==REF,'rank')
    r.prior()
class Pathway:
    def __init__(self,rows,new=False):
        self.names=grid(new)[0];self.new=new;self.rows=rows
        self.cue=np.zeros((len(rows),64),bool)
        for i,v in enumerate(rows):
            k='P' if v['panel']=='organ' else 'N'
            self.cue[i,np.array(v['spans'][k])+64-len(v['ids'])]=True
        need(np.array_equal(self.cue[::2],self.cue[1::2]),'cue')
        self.rank=read(r.D/'rank.json')
    def start(self,t,l,layer):
        self.layer=layer
        self.mask=t.tensor(self.cue,device='cuda')
        self.flip=t.arange(8,device='cuda')^1
        self.sel={}
        if not self.new and l in (28,34):
            for key,rank in [('vi','value_input'),('vo','value_axis'),('up','full_up'),('lu','layer_up')]:
                for j,name in enumerate(self.names):
                    if name.startswith(key+'_'):
                        method=name.split('_')[1]
                        tpe={'p':'product','w':'weight','r':'random','f':'product','l':'product'}[method[0]]
                        ids=self.rank[rank][tpe]
                        N=len(ids) if method=='full' else int(method[1:]) if method!='less32' else 32
                        self.sel[j]=(key,method,t.tensor(ids[:N],device='cuda'))
    def context(self,t,l,j,raw,Q,K,V,mask):
        self.zone=self.mask[8*j:8*j+8]
        self.K=K;self.V=V
        if l!=28 or self.new:return
        X=self.layer.input_layernorm(raw).float()
        w=self.layer.self_attn.v_proj.weight[128:256].float()
        dx=X[self.flip]-X
        v=V[:,6].clone();delta=v[self.flip].float()-v.float()
        vv={}
        for a,(key,method,ids) in self.sel.items():
            if key not in ('vi','vo'):continue
            if key=='vo':
                d=t.zeros_like(delta)
                d[:,:,ids]=delta[:,:,ids]
            elif method=='full':d=delta
            else:d=t.nn.functional.linear(dx[:,:,ids],w[:,ids])
            if method=='less32':d=delta-d
            vv[a]=t.where(self.zone[:,:,None],v.float()+d,v.float()).to(v.dtype)
        self.vv=vv
    def mix(self,t,l,j,beg,last,keys,vals):
        for slot in range(beg,last):
            name=self.names[slot];p=slot-beg
            if name in ('fullcue','fullrest') or (l==28 and name in ('cue','cueV','rest')):
                z=self.zone if name in ('cue','cueV','fullcue') else ~self.zone
                for dest,src in [(keys,self.K),(vals,self.V)]:
                    dest[p,:,:,:-1]=t.where(z[:,None,:-1,None],dest[p,:,:,:-1],src[:,:,:-1])
            if l==28 and not self.new and slot in self.vv:
                vals[p,:,6,:-1]=self.vv[slot][:,:-1]
    def outputs(self,t,l,j,heads):
        if l==28 and not self.new:
            for k in ['vi_full','vo_full']:
                need(t.equal(heads[self.names.index(k)],heads[self.names.index('cueV')]),'native V')
    def product(self,t,l,j,mid,G,U,mod):
        i=self.names.index
        for dest,source in [('reset28','base'),('reset6','base'),('transfer6','h6')]:
            for z in [G,U]:z[:,i(dest),9998]=z[:,i(source),9998]
        if self.new:return
        x=mid.float();w=mod.up_proj.weight[9998].float()
        for k,(key,method,ids) in self.sel.items():
            if key not in ('up','lu'):continue
            ref=i('all' if key=='up' else 'layer28')
            if method=='full':U[:,k,9998]=U[:,ref,9998]
            else:
                d=((x[:,ref,ids]-x[:,0,ids])*w[ids]).sum(1)
                base=U[:,0,9998].float()
                U[:,k,9998]=U[:,ref,9998].float()-d if method=='less32' else base+d
    def end(self,t,l,out,old):
        if not self.new:
            expected=np.load(h.D/f'last{l+1}.npy',mmap_mode='r') if l in [33,39] else None
            if expected is not None:
                for name,arm in [('g1','g1'),('layer28','layer28'),('layer30','layer30'),('multi6','head6')]:
                    need(np.array_equal(old.bits(out[:,self.names.index(name)]),expected[:,list(h.ARM).index(arm)]),'shared path')
        if l==28:self.vv={}
        self.K=None;self.V=None
def run(q,s):
    names,key,val=grid(False)
    engine.run(q,D,key,val,{0:'base',1:'all',6:'early_kv',7:'mid_kv',30:'full_noun',31:'full_other'},extra=Pathway(q['cases']))
def heads_eval(v,ref,mask,names,groups):
    i=names.index
    head=np.stack([v[:,i('h'+str(k))] for k in h.G1],1)
    other=np.delete(head,1,1).mean(1)
    loss=v[:,i('layer28')]-v[:,i('less6')]
    F=np.column_stack([head[:,1],head[:,1]-other,loss,v[:,i('h6')]-v[:,i('reset6')],v[:,i('cueV')],v[:,i('value')]-v[:,i('key')]])
    rep={}
    for tag in ['all','NP','PN']:
        sub=mask if tag=='all' else mask&groups[tag]
        if not sub.any():continue
        ids=np.unique(groups['pairid'][sub])
        vals=h.project(F[sub],ref[sub])
        _,keys=np.unique(groups['pairid'][sub],return_inverse=True)
        weights=np.zeros((len(ids),7))
        np.add.at(weights,keys,np.column_stack([F[sub],ref[sub]])*ref[sub,None])
        boot=np.random.default_rng(4470).multinomial(len(ids),np.ones(len(ids))/len(ids),4000)@weights
        if not (boot[:,-1]>0).all():continue
        lo,hi=np.quantile(boot[:,:-1]/boot[:,-1:],[.025,.975],axis=0)
        rep[tag]=dict(n=int(sub.sum()),pairs=len(ids),beta=vals.tolist(),lo=lo.tolist(),hi=hi.tolist())
    return dict(metrics=rep,labels=['h6','gap','omit_loss','reset_loss','cueV','V_minus_K'],passed=bool('all' in rep and
        rep['all']['pairs']>=20 and all(t in rep and rep[t]['beta'][0]>=.05 and rep[t]['lo'][1]>0 for t in ['NP','PN'])))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    names=s['arms'];i=names.index
    raw=np.load(D/'scores.npy')
    stats,table,groups,v,z=h.summarize(q,s,D,names,raw)
    groups['pairid']=np.arange(len(v))//8
    for nm in ['vi_full','vo_full']:need(np.array_equal(raw[:,i(nm)],raw[:,i('cueV')]),'full control')
    rep=heads_eval(v,v[:,1],groups['test'],names,groups)
    rep['sparse']={}
    for path in ('vi','vo','up','lu'):
        results={}
        for tag in ('NP','PN'):
            mask=groups[tag];ref=v[mask,i(path+'_full')]
            def val(method):return float(v[mask,i(path+'_'+method)]@ref/(ref@ref))
            positive=bool(ref@v[mask,1]>0)
            results[tag]=dict(positive=positive,projection=val('p32'),control=max(val('r32'),val('w32')))
        results['passed']=all(z['positive'] and z['projection']>=.50 and z['projection']>z['control'] for z in results.values())
        rep['sparse'][path]=results
    return rep,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,5)
