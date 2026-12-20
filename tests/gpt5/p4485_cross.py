"""Out-of-frame intervention transfer; compare a true alias with the same-genus false alias."""
import p4485_forecast as fc,p4485_read as rd
from p4485_forecast import *
ROOT=BASE/'cross';D=ROOT/'local';PF=ROOT/'preflight.json'
PARENT='405e0e3bde3ec772647c135a504c4c3466f208a6f9861fd6be47d10d8e5c8b78'
ARMS=['base','self','all','cut','own','same','alias','neighbor','false','rotated','aliasz','falsez']
L=len(ARMS);idx=ARMS.index
def origin():
    v,f=rt.layout()
    get=lambda k,w:v[k,w].transpose(3,0,1,2).flatten()
    return np.concatenate([get(0,slice(0,47)),get(0,slice(47,None)),get(1,slice(0,47)),get(1,slice(47,None))])
def design():
    a=dataset(fresh);rows=a['cases']
    q=dict(a,cases=[rows[i] for i in origin()])
    return init(__file__,'cross','跨问序整段读入复核，同物异名与同属错名正面对比',
       '同名阻断可跨问序预报，按物名读出的内容能否跨学名和俗名区分同属植物。',
       '旧句式的部位在前作来源，物名在前作接收。已见异色 47 属 40 科和同色 85 属 44 科分开。'
       '固定双头的物名贡献，用相同范数的本种异名和同属错种异名救援，再测 9998。',
       'Unopened effects on NP, exposed baselines. NP 376 different and 680 same, plus matched PN card 1056 for '
       'both (contrast existing 680 old PN sentence only as secondary forecast). 47 genera family disjoint from 85, previously used for P4484 ridge, '
       'no fitting here. No novel species claim. Gate old baseline unique first hue >=.65 per panel, each '
       'part and name >=.55. A-B old PN predicts new NP live both-head V knockout. Require R>.10 and '
       'gain >=.05 lower>0 vs alias and zero on BOTH panels. Novel rescue: both terminal heads fixed to '
       'clean minus natural name contribution plus donor PN term matched in norm to clean name term per '
       'head/question, compared to roll, opposite taxon same form and false alias. Primary alias vs false '
       'gain >.05 lower>0 and alias recovery >.10 lower>0, on species contrasts of both panels. Same vs '
       'neighbor positive control same threshold. Self restore exact and RMS matching .95..1.05. '
       'Absolute score projection, 9998 clamp, direction wins and reference-eligible flowers descriptive. '
       '4000 family resamples seed4475. No persistent change. PN different receives PN donors as diagnostic only. '
       '2700s, 1GiB CUDA.',q,dict(parent=PARENT,arms=ARMS),['p4485_forecast.py','p4485_read.py'],True,
       boundary='B28/H6 B30/H5 name segment and terminal, B34/9998, answer')
def gates(q):
    rows=q['cases'];a=np.load(fresh.D/'main_base.npz')['scores'][origin()]
    good=b.color(a,q)>=0;out=[]
    for sl,order in [(slice(0,376),'NP'),(slice(376,1056),'NP'),(slice(1056,1432),'PN'),(slice(1432,None),'PN')]:
        v=rows[sl];y=good[sl].reshape(2,-1,2).mean(1)
        need(all(u['order']==order for u in v) and good[sl].mean()>=.65 and y.min()>=.55,'baseline')
        out.append(y.tolist())
    need(not set(u['family'] for u in rows[:376])&set(u['family'] for u in rows[376:1056]),'family')
    pn=read(flow.D/'questions.json')['cases']
    need(all(a['case_id']!=b0['case_id'] and a['text']!=b0['text'] and a['noun']==b0['noun'] for a,b0 in zip(rows[1432:],pn,strict=True)),'sentence vs card')
    for a0,b0 in zip(rows[:1056],rows[1056:],strict=True):
        need(all(a0[k]==b0[k] for k in ['code','taxon','name','noun','field','family']),'alignment')
    return out
def prior():
    fc.prior();b.prior(rd);need(file_sha(rd.D/'index.json')==PARENT,'parent')
    prev.source(fresh,['questions.json','main_base.npz','main_28.npz','main_30.npz'])
    gates(design()[1])
def run(q,s):
    save(D/'questions.json',q);save(D/'gate.json',gates(q))
    t,old,log=base.n.runner(D,2700,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];N=len(rows);need(N==2112,'size')
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        reg=t.tensor(paths.role(rows),device='cuda')
        mask0=reg==2
        states=[];meta=[];ends=[]
        for i in range(0,N,8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8])
            states.append(x);meta.append((mask,rot))
        for l in range(40):
            check_write(D,2**30);keep={}
            def store(k,val):keep.setdefault(k,[]).append(val.contiguous().clone())
            with net.block(l) as layer:
                ml=layer.mlp;att=layer.self_attn
                if l in HEAD:
                    h=HEAD[l];sl=slice(h*128,(h+1)*128)
                    H=t.from_numpy(np.load(fresh.D/f'main_{l}.npz')['head'][origin(),:128].copy()).view(t.bfloat16).cuda().float()
                    chunks=[]
                    for j,(raw,(_,rot)) in enumerate(zip(states,meta)):
                        ix=slice(j*8,j*8+8)
                        q0,k0,v0=net.qkv(layer,raw,rot)
                        score=(q0[:,h,-1:].float()*k0[:,h].float()).sum(-1)*att.scaling
                        prob=score.masked_fill(reg[ix]==0,-t.inf).softmax(1)
                        chunks.append(((prob*mask0[ix])[:,:,None]*v0[:,h].float()).sum(1))
                    term=t.cat(chunks)
                    donor=term[1056:].repeat(2,1)
                    store('natural',term)
                    def mag(x):return x.norm(dim=1,keepdim=True)
                    def transfer(x):return x*(mag(term)/mag(x))
                    need(float(mag(donor).min())>0,'magnitude')
                    ii=t.arange(N,device='cuda')
                    target=dict(cut=H-term,own=H)
                    for k,w in [('same',0),('alias',1),('neighbor',2),('false',3)]:
                        target[k]=H-term+transfer(donor[ii^w])
                    target.update(rotated=H-term+transfer(donor[ii^1]).roll(1,-1),aliasz=target['alias'],falsez=target['false'])
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<28:
                        if l==27:ends.append(states[j][:,-1][None].expand(L,-1,-1).contiguous())
                        continue
                    Y=ends[j]
                    _,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1);v=kv(V,v1)
                        if l in HEAD:
                            if beg<=2<end:v[2-beg,:,h].masked_fill_(mask0[ix,:,None],0.)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        need(t.equal(heads[0,:,sl].float(),H[ix]),'natural head')
                        heads[1,:,sl]=heads[0,:,sl]
                        for k,x in target.items():heads[idx(k),:,sl]=x[ix].to(heads.dtype)
                        mag0=(heads[4:10,:,sl].float()-heads[3,:,sl].float()).norm(dim=-1)
                        store('dose',mag0.T)
                    pre=pack(Y)+att.o_proj(pack(heads))
                    mid=layer.post_attention_layernorm(pre)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        store('z',z[:,:L,9998])
                        for k in ['aliasz','falsez']:z[:,idx(k),9998]=z[:,0,9998]
                        M=ml.down_proj(z)
                    else:M=ml(mid)
                    ends[j]=unpack(pre+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'base')
                if keep:
                    np.savez(D/f'block{l}.npz',**{k:old.bits(t.cat(v)) if k=='z' else t.cat(v).cpu().numpy() for k,v in keep.items()})
            if l%2:log('B'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous()
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)

def panel(x,source,rows,dose):
    g=len(x)//8;f=np.array([u['family'] for u in rows[:4*g:4]])
    def fold(y):return y.reshape(2,g,2,2,-1).transpose(1,0,2,3,4)
    def dif(y):
        u=fold(y);return (u[:,:,0]-u[:,:,1]).reshape(g,-1)
    def predict(z):
        Y=dif(x[:,2]-x[:,0]);pred=dif(z)
        out=flow.prev.test_forecast(Y,pred,dif(z[np.arange(len(x))^1]),f)
        out['zero']=flow.prev.test_forecast(Y,pred,np.zeros_like(Y),f)['passed']
        return out
    forecast=predict(source[:,2]-source[:,0]);out=dict(forecast=forecast,groups=g,families=len(set(f)))
    if g==85:
        y=center(np.load(fc.D/'locked.npz')['guess'][:,2])
        out['sentence']=predict(y)
    clean=x[:,0]-x[:,3]
    A=lambda y:flow.alignment(dif(y),dif(clean),f)
    abs0=lambda y:flow.alignment(fold(y).reshape(g,-1),fold(clean).reshape(g,-1),f)
    out['species']={k:A(x[:,i]-x[:,3]) for i,k in enumerate(ARMS)}
    out['absolute']={k:abs0(x[:,i]-x[:,3]) for i,k in enumerate(ARMS)}
    for u,v in [('same','neighbor'),('alias','false'),('aliasz','falsez')]:
        gap=x[:,idx(u)]-x[:,idx(v)]
        ci=A(gap);a=out['species'][u]
        out[u]=dict(net=ci,win=int(((dif(gap)*dif(clean)).sum(1)>0).sum()),
            passed=a[0]>.10 and a[1]>0 and ci[0]>.05 and ci[1]>0)
    out['dose']=[(np.linalg.norm(d.astype(float),axis=0)/np.linalg.norm(d[:,0].astype(float))).tolist() for d in dose]
    out['dose_pass']=all(.95<=v<=1.05 for entry in out['dose'] for v in entry)
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw=np.load(D/'scores.npy');need(np.isfinite(raw).all() and q==read(D/'questions.json'),'raw')
    need(gates(q)==read(D/'gate.json') and np.array_equal(raw[:,0],raw[:,1]) and
        np.array_equal(raw[:,0],raw[:,4]),'self')
    need(np.array_equal(raw[:,0,:15],np.load(fresh.D/'main_base.npz')['scores'][origin(),:15]),'baseline')
    x=center(raw);rows=q['cases'];report={};tab=[];stats=[]
    pick=b.color(raw.reshape(-1,16),q).reshape(len(rows),L)
    for key,sl in [('different',slice(0,376)),('same',slice(376,1056))]:
        dose=[np.load(D/f'block{l}.npz')['dose'][sl] for l in HEAD]
        rep=panel(x[sl],x[1056:][sl],rows[sl],dose)
        report[key]=rep
        p=pick[sl]
        ok=np.array([v['field']=='flower' and p[i,0]==v['gold'] for i,v in enumerate(rows[sl])])
        broken=p[:,0]!=p[:,3]
        for i,k in enumerate(ARMS):
            change=p[:,0]!=p[:,i]
            stats.append(dict(panel=key,arm=k,species=rep['species'][k][0],absolute=rep['absolute'][k][0],
                changed=int(change.sum()),eligible=int(ok.sum()),lost=int((ok&broken).sum()),
                saved=int((ok&broken&~change).sum()),new=int((ok&~broken&change).sum())))
    reps=list(report.values())
    report.update(transfer=all(v['forecast']['passed'] and v['forecast']['zero'] for v in reps),
        positive=all(v['same']['passed'] and v['dose_pass'] for v in reps),
        identity=all(v['alias']['passed'] and v['dose_pass'] for v in reps))
    tab=[dict(id=v['case_id'],field=v['field'],noun=v['noun'],color=pick[i].tolist()) for i,v in enumerate(rows)]
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
