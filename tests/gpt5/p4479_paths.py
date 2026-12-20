"""Acquire only missing B28 prefix and terminal QK/VO sources, verify against stored sentence fields."""
import p4479_trace as t0
from p4479_trace import (ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,make,dataset)
import p4476_cuda as base
ROOT=BASE/'paths';D=ROOT/'local';PF=ROOT/'preflight.json'
HEAD={28:6,30:5}
EXTRA=['p4476_cuda.py','p4472_native.py','p4466_address.py','p4477_cuda.py']
RULE=('P4478 sentence 680 main questions. Only missing prefix entering B28 and Q,K,V terminal attention provenance '
 'for B28/H6 and B30/H5 plus adjacent control. Full 64 pad, BF16, CUDA. Check prefix noun end and last bitwise '
 'against all preserved hs0..31 and weight parity. Reconstruct attention with valid prefix including self. '
 'Require error / native norm <=.01 each layer, combined head and adjacent; decompose into N/P/other contributions. '
 'Selectivity and probability mass do not establish causality. No gate threshold change. Resource 12 GiB GPU free, '
 '9 GiB RAM, 1GiB disk 1800s. No answer-selected subset.')
def design():
    q=dataset(sent)
    plan,_,s=make(__file__,'paths','P4479 同色整句的第 28、30 块注意力逐词来源',
      '两个指定头在末列从物名和花果词取得的值可分别重建，提供逐位置干预条件。',
      '只补采原场没有的完整前缀与目标头和邻头的旋转后查询、键和值，对两处旧读出逐位比对。',
      RULE,q,dict(heads={'28':6,'30':5},seed=4440,parent=file_sha(sent.D/'index.json'),audit=t0.REF),
      EXTRA,True,list(range(32)),'Natural replay at noun end and answer. B28 full prefix plus B28/H6,H7 and B30/H5,H6 QKV.')
    plan['acquisition']['capture']['readouts']=['noun','answer']
    validate_plan(plan);return plan,q,s
def prior():
    need(file_sha(LAST/'verification.json')==t0.REF and read(sent.D/'main_gate.json')['passed'],'previous')
    b.prior(sent)
def role(rows):
    reg=np.zeros((len(rows),64),np.int8)
    for i,u in enumerate(rows):
        off=64-len(u['ids']);reg[i,off:]=1
        for label,k in [(2,'N'),(3,'P')]:reg[i,np.array(u['spans'][k])+off]=label
    need((reg[:,-1]==1).all() and ((reg==3).sum(1)>=1).all() and ((reg==2).sum(1)>=1).all(),'spans')
    return reg
def run(q,s):
    t,old,log=base.n.runner(D,1800,12)
    t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];need(len(rows)==680,'count')
    save(D/'questions.json',q);np.save(D/'roles.npy',role(rows))
    with t.inference_mode():
        net=old.Stream(q['snapshot']);need(net.G==5,'gqa')
        state=[old.inputs(net,rows[j:j+8]) for j in range(0,len(rows),8)]
        x=[a[0] for a in state];rest=[v[1:] for v in state];del state
        def parity(l):
            v=np.concatenate([old.bits(a[t.arange(8,device='cuda')[:,None],meta[2]]) for a,meta in zip(x,rest,strict=True)])
            need(np.array_equal(v,np.load(sent.D/f'main_hs{l:02d}.npy',mmap_mode='r')),'replay '+str(l))
        parity(0)
        for l in range(31):
            if l==28:
                fp=np.lib.format.open_memmap(D/'prefix.npy','w+',np.uint16,(680,64,5120))
                for j,v in enumerate(x):fp[j*8:j*8+8]=old.bits(v)
                fp.flush();del fp
            with net.block(l) as layer:
                if l in HEAD:
                    h=HEAD[l];ind=slice(h,h+2)
                    data=[]
                    for y,meta in zip(x,rest,strict=True):
                        Q,K,V=net.qkv(layer,y,meta[1])
                        data.append((old.bits(Q[:,ind,-1]),old.bits(K[:,h]),old.bits(V[:,h])))
                    a=layer.self_attn
                    need(h//net.G==(h+1)//net.G,'KV group')
                    np.savez(D/f'qkv{l}.npz',**{key:np.concatenate(z) for key,z in zip(['q','k','v'],zip(*data),strict=True)},
                        o=old.bits(a.o_proj.weight[:,128*h:128*(h+2)]),scale=a.scaling)
                x=[old.apply(layer,y,meta[0],meta[1]) for y,meta in zip(x,rest,strict=True)]
            parity(l+1)
            if l%3==0 or l>=27:log('replay',l+1,31)
def source(l):
    raw=np.load(D/f'qkv{l}.npz');reg=np.load(D/'roles.npy')
    q,k,v=[f64(raw[key]) for key in ['q','k','v']]
    score=(q@k.transpose(0,2,1))*raw['scale']
    score=np.where(reg[:,None,:]>0,score,-np.inf)
    a=np.exp(score-score.max(-1,keepdims=True));a/=a.sum(-1,keepdims=True)
    return a,v,reg
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(read(D/'questions.json')==q and np.array_equal(role(q['cases']),np.load(D/'roles.npy')),'rows')
    need(np.array_equal(np.load(D/'prefix.npy',mmap_mode='r')[:,-1],np.load(sent.D/'main_hs28.npy',mmap_mode='r')[:,-1]),'prefix')
    table=[];stats=[];rep={}
    for l,h in HEAD.items():
        a,v,reg=source(l);native=np.load(sent.D/f'main_{l}.npz');pred=a@v
        need(np.array_equal(native['o'],np.load(D/f'qkv{l}.npz')['o']),'weight')
        y=f64(native['head']).reshape(len(v),2,128)
        for j in range(2):
            rel=float(np.linalg.norm(pred[:,j]-y[:,j])/np.linalg.norm(y[:,j]))
            need(rel<.01,'reassembly')
            row=dict(layer=l,head=h+j,relative=rel)
            for label,z in [('name',2),('part',3),('other',1)]:
                wt=a[:,j]*(reg==z)
                delta=(wt[:,None,:]@v)[:,0]
                mass=wt.sum(1)
                row[label]=float(mass.mean())
                energy=np.linalg.norm(delta,axis=1)
                row[label+'_rms']=float(np.sqrt(np.mean(energy**2)))
                for i,u in enumerate(q['cases']):
                    table.append(dict(id=u['case_id'],taxon=u['taxon'],field=u['field'],name=u['name'],layer=l,head=h+j,
                        role=label,mass=float(mass[i]),amplitude=float(energy[i])))
            stats.append(row);rep[str(l)+'_'+str(h+j)]=row
    return rep,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
