"""P4503. Select V groups and query heads exclusively by development B25 residual change."""
from p4503_base import *
ROOT=BASE/'select';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior03()
def design():
    return plan03(__file__,'select','只用开发科的 B25 输出变化冻结候选值头与输出列',
      '全量换 V 时，若一个 KV 组经 O 写入的平方长度居首，它可能在后续花果差和同属双差中也有因果作用。',
      '只读取旧开发 376 题至 B25。比较自然前文、只换花果前文 V，保留末位自身。按每组各自在输出矩阵上的投影长度排序，不看测试分数。',
      'Selection only. 8 GQA groups, 5 heads each. Rank by sum over development rows of squared norm after '
      'output projection of the 5-head change. Freeze top two, third-ranked group as comparator, and highest '
      'single projected head in the best group. Verify both replays and exact zero prefix difference before cue. '
      'Acquisition stops at B25. No behavioral claim. CUDA2700s 72MiB.',dict(layer=25,development=DEV),[],True)
def run(q,s):
    save99(D,q,REF03);rows=q['cases'][:DEV];pos=strata(q)[:DEV]
    t,old,log=live.runner(D)
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        need(net.H==40 and net.G==5,'GQA')
        states=[];meta=[];heads=[]
        for i in range(0,DEV,8):
            x,m,r,_=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((m,r))
        for l in range(26):
            with net.block(l) as layer:
                for j,(mask,rot) in enumerate(meta):
                    x=states[j]
                    if l<25:states[j]=old.apply(layer,x,mask,rot);continue
                    a=layer.self_attn
                    Q,K,V=net.qkv(layer,x,rot)
                    z=t.arange(64,device='cuda')[None,:]<t.tensor(pos[8*j:8*j+8],device='cuda')[:,None]
                    need(t.equal(x[z],x.roll(4,0)[z]),'prefix')
                    alt=V.roll(4,0);alt[:,:,-1]=V[:,:,-1]
                    pair=[]
                    for v in [V,alt]:
                        p=t.nn.functional.scaled_dot_product_attention(Q,K,v,attn_mask=mask,scale=a.scaling)
                        pair.append(p[:,:,-1].reshape(8,5120).contiguous())
                    heads.append(t.stack(pair,1))
                if l==25:
                    np.save(D/'heads.npy',old.bits(t.cat(heads)))
                    np.save(D/'output.npy',old.bits(layer.self_attn.o_proj.weight))
            if l%4==3 or l==25:log('B'+str(l),l+1,26)
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    a=f64(np.load(D/'heads.npy'));w=f64(np.load(D/'output.npy'))
    need(a.shape==(376,2,5120) and w.shape==(5120,5120),'layout')
    d=a[:,1]-a[:,0]
    def lengths(count):
        return np.stack([np.sum((x@y.T)**2,1) for x,y in zip(np.split(d,count,axis=1),np.split(w,count,axis=1))],1)
    g=lengths(8);h=lengths(40)
    rank=np.argsort(-g.sum(0),kind='stable').tolist()
    k=rank[0]*5;head=k+int(np.argmax(h[:,k:k+5].sum(0)))
    rep=dict(rank=rank,head=head,groups=g.sum(0).tolist(),queries=h.sum(0).tolist(),
             correct_prefix=DEV,projection='real arithmetic on saved BF16 outputs and W_O')
    out=[dict(target='B25',group=i,energy=float(g[:,i].sum()),rank=rank.index(i)+1) for i in range(8)]
    tab=[dict(case=r['case_id'],noun=r['noun'],**{'g'+str(l):float(v) for l,v in enumerate(y)}) for r,y in zip(q['cases'][:DEV],g)]
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
