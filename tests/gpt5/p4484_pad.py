"""Check whether the neutral name decoder survives removing the suffix and aligning active prefixes at zero."""
import p4484_prefix as pr
from p4484_map import *
ROOT=BASE/'pad';D=ROOT/'local';PF=ROOT/'preflight.json'
REF0='66dd756a484d7d1644593c96684168b857ed589cf8ad3f7839bad83a8d9c275d'
RULE=('Technical replication of hs15 neutral R after observing padding dependence at PN part. Original neutral '
 'and 47 dev NP records, truncate at name last, hold left start constant vs prior or use fixed zero start '
 'for all. Match unpadded positions. Require same-pad truncated replay bitwise vs archived name, then '
 'compare centered 11 species contrast prediction on prior neutral questions with right-padded dev/test '
 'using unchanged ridge. Stability abs delta R<=.01 and no change of pass at .10. Does not test '
 'right-padded answer logits or new species. GPU 1800s, 1GiB reserve, <10 MiB.')
def data():
    v,f=layout();a=source()['cases'];q=pr.build()
    train=[a[i] for i in v[0,:47,:,:,0].flatten()]
    test=[u for u in q['cases'] if u['stage']=='main' and u['frame']=='record'][:340]
    rows=[]
    for i,x in enumerate(train+test):
        n=x['spans']['N'][-1]+1
        rows.append(dict(x,case_id='cut.'+str(i),stage='main',pos=[n-1],ids=x['ids'][:n],
            text=toktext(x,n),origin=x['case_id'],offset=64-len(x['ids']),spans={'N':x['spans']['N']},field='withheld'))
    return dict(q,cases=rows)
def toktext(x,n):
    return x['text'][:x['text'].rfind(x['noun'])+len(x['noun'])]
def design():
    return init(__file__,'pad','去掉全部后缀并统一起始位置的前缀精度审计',
        '同物名未见任务的有限预测信号在物理起点统一后仍然存在。',
        '按同样位置去后缀逐位复核，固定起点重算旧开发与新中性物名，重用同一算法。',RULE,data(),
        dict(parent=REF0),['p4484_map.py','p4484_align.py','p4484_prefix.py'],True,range(16),'Final name only; all subsequent tokens omitted.')
def prior():
    pr.prior();b.prior(pr);need(file_sha(pr.D/'index.json')==REF0,'prior')
def history():
    v,f=layout()
    old=np.load(fresh.D/'main_hs15.npy',mmap_mode='r')[v[0,:47,:,:,0].flatten(),0]
    return np.concatenate([old,np.load(pr.D/'main_name.npy')[0]])
def run(q,s):
    save(D/'questions.json',q);tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    rows=q['cases'];need(len(rows)==528 and all(tok.decode(u['ids'])==u['text'] for u in rows),'token identity')
    t,old,log=base.n.runner(D,1800,12);t.backends.cuda.matmul.allow_tf32=False
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        states=[];meta=[];dev='cuda';ar=t.arange(64,device=dev)
        for same in [True,False]:
            for j in range(0,len(rows),8):
                batch=rows[j:j+8]
                ids=t.full((8,64),int(net.cfg.pad_token_id or 0),dtype=t.long)
                start=t.tensor([u['offset'] if same else 0 for u in batch],device=dev)
                end=start+t.tensor([len(u['ids']) for u in batch],device=dev)-1
                for i,u in enumerate(batch):
                    k=u['offset'] if same else 0
                    ids[i,k:k+len(u['ids'])]=t.tensor(u['ids'])
                x=net.net.model.embed_tokens(ids.cuda())
                valid=(ar[None]>=start[:,None])&(ar[None]<=end[:,None])
                pos=(valid.long().cumsum(1)-1).clamp(min=0)
                mask=valid[:,None,None,:]&t.ones(64,64,dtype=t.bool,device=dev).tril()
                states.append(x);meta.append((mask,net.rope(x,pos),end))
        for l in range(15):
            with net.block(l) as layer:states=[old.apply(layer,x,m,r0) for x,(m,r0,_) in zip(states,meta)]
            if l%3==2:log('B'+str(l),l+1,15)
        h=old.bits(t.cat([y[t.arange(8,device=dev),j] for y,(_,_,j) in zip(states,meta)]))
        need(np.array_equal(h[:528],history()),'native cut')
        np.save(D/'aligned.npy',h[528:])

@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(read(D/'questions.json')==q,'rows');v,f=layout()
    u=f64(history());z=f64(np.load(D/'aligned.npy'));T=targets()['color'][:94].reshape(94,-1)
    raw=np.load(pr.D/'main_raw.npz')['scores'][:680]
    a0=center(raw).reshape(2,85,2,2,-1);Y=np.stack([diff(w) for w in a0],1).reshape(85,-1)
    def out(t):
        X=unit(diff(t.reshape(132,2,2,-1)))
        return ridge(X[:94],X[94:],T).reshape(85,-1)
    A=out(u);B=out(z);delta=np.linalg.norm(u-z,axis=1)/np.linalg.norm(u,axis=1)
    report=flow.prev.test_forecast(Y,B,A,f[47:])
    need(abs(report['simple'][0]-read(pr.D/'conclusion.json')['color']['zero']['R'][0])<1e-10,'baseline')
    report['stable']=abs(report['gain'][0])<=.01 and (report['R'][0]>.10)==(report['simple'][0]>.10)
    report['max']=float(delta.max());report['mean']=float(delta.mean())
    tab=[dict(id=x['case_id'],origin=x['origin'],noun=x['noun'],relative=float(v0)) for x,v0 in zip(q['cases'],delta)]
    stats=[dict(pair=i,family=str(f[i+47]),observed=float((y*y).sum()),old=float(((y-a)**2).sum()),
         new=float(((y-b0)**2).sum())) for i,(y,a,b0) in enumerate(zip(Y,A,B))]
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
