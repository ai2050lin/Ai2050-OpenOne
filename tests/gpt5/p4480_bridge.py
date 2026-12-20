"""Selective restoration of native B33 units; interrogate B34/9998 and real output."""
import p4480_relay2 as relay
from p4480_relay2 import (exp,tan,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,LAST,BASE,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,masks,TAGS,MODES)
ROOT=BASE/'bridge';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='4b3f0f6da4fd61d3b0eaf17eaa95eb6300cc49440904dc1a3c4e8a21bd2b13f2'
RULE=('Restore natural B33 products before Wdown for each arm, selected from locked natural calculation only. Require '
 'exact base and self hs29:40, initial scores (15 fields) and exact masked reference g,u,z,scores vs initial stage. '
 'Report change relative to blocked u, not natural. Also baseline-relative error and alignment of centered colors '
 'and strict first losses. Ratios are aggregation of squared shifts, not proportion explained. '
 'The secondary relative improvement on flowers compares same format to neighbor, same species alternate name to '
 'different species alternate name, and same query to matching fruit, paired family lower. ')
def design():
    return tan.study(__file__,'bridge','P4480 单独恢复第 33 块原生单元能否改变 9998 及花色',
       '按双向导数预选单元比单看激活或下游灵敏度更有效，跨名集合可能仍有物种选择性。',
       '实际阻断后只复原第 33 块乘积，比较同题、异名、同色近邻及另一部位选定的编号。',RULE+relay.RULE,
       dict(seed=4440,parent=REF,lock=file_sha(relay.D/'sets.npz'),arms=ARMS),relay.EXTRA+['p4480_relay2.py'])
def prior():
    need(file_sha(relay.D/'index.json')==REF and file_sha(relay.D/'sets.npz')==read(relay.D/'conclusion.json')['lock'],'relay')
    for m in [exp,relay,paths,sent]:b.prior(m)
def run(q,s):
    save(D/'questions.json',q);cuda(D,q,dict(np.load(relay.D/'sets.npz')))
ARMS=['base','self']+[tag+'_'+mode for tag in TAGS for mode in MODES]
I={k:j for j,k in enumerate(ARMS)}
L=len(I)
def loc(tag,m='block'):return I[tag+'_'+m]
def cuda(d,q,locked):
    t,old,log=base.n.runner(d,2700,12)
    t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];N=len(rows);need(N==680 and L==len(ARMS)<=64,'size')
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    def bf(x):return t.from_numpy(x.copy()).view(t.bfloat16).cuda()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        prefix=np.load(paths.D/'prefix.npy',mmap_mode='r')
        states=[bf(prefix[i:i+8]) for i in range(0,N,8)]
        del prefix
        meta=[old.inputs(net,rows[i:i+8])[1:3] for i in range(0,N,8)]
        ends=[x[:,-1][None].expand(L,-1,-1).contiguous() for x in states]
        mask0=t.from_numpy(masks(rows)).cuda()
        index={k:t.from_numpy(locked[k].astype('int64')).cuda() for k in MODES[1:-1]}
        for l in range(28,40):
            check_write(d,2**30);keep={}
            def store(key,val):keep.setdefault(key,[]).append(val.clone().contiguous())
            with net.block(l) as layer:
                att=layer.self_attn;mlp=layer.mlp
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(8*j,8*j+8);raw=states[j];Y=ends[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    _,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,8):
                        end=min(L,beg+8);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut]
                            return buf
                        a=kv(K,k1);v=kv(V,v1)
                        if l in HEAD:
                            for r,tag in enumerate(TAGS):
                                lo=max(beg,loc(tag));hi=min(end,loc(tag)+len(MODES))
                                if hi>lo:v[lo-beg:hi-beg,:,HEAD[l]].masked_fill_(mask0[r,ix][None,:,:,None],0.)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        h=HEAD[l];sub=slice(128*h,128*(h+1))
                        heads[1,:,sub]=heads[0,:,sub]
                        store('heads',heads[[0,loc('end'),loc('early')],:,sub].transpose(0,1))
                    pre=pack(Y)+att.o_proj(pack(heads))
                    mid=layer.post_attention_layernorm(pre)
                    if l==33:
                        prod=mlp.act_fn(mlp.gate_proj(mid))*mlp.up_proj(mid)
                        for r,tag in enumerate(TAGS):
                            orig=prod[:,loc(tag)]
                            for key in MODES[1:-1]:
                                idx=index[key][r,ix]
                                source=prod[:,0].gather(1,idx)
                                cell=prod[:,loc(tag,key)]
                                need(t.equal(orig,cell),'exposure')
                                cell.scatter_(1,idx,source)
                                need(t.equal(cell.gather(1,idx),source),'graft')
                            prod[:,loc(tag,'whole')]=prod[:,0]
                            idx=index['self128'][r,ix]
                            store(tag+'selected',t.stack([v.gather(1,idx) for v in [prod[:,0],orig]],1))
                        prod[:,1]=prod[:,0]
                        M=mlp.down_proj(prod)
                    elif l==34:
                        col=9998;G=mlp.gate_proj(mid);U=mlp.up_proj(mid);z=mlp.act_fn(G)*U
                        store('gate',G[:,:L,col]);store('up',U[:,:L,col]);store('z',z[:,:L,col])
                        M=mlp.down_proj(z)
                    else:M=mlp(mid)
                    ends[j]=unpack(pre+M)
                out=t.cat(ends,1).transpose(0,1).contiguous()
                target=np.load(sent.D/f'main_hs{l+1:02d}.npy',mmap_mode='r')[:,-1]
                need(all(np.array_equal(old.bits(out[:,r]),target) for r in [0,1]),'terminal '+str(l))
                if keep:np.savez(d/f'block{l}.npz',**{k:(t.cat(y).cpu().numpy() if k.endswith('dose') else old.bits(t.cat(y))) for k,y in keep.items()})
            log('B'+str(l),l-27,13)
        del states,ends
        np.save(d/'scores.npy',base.util.logits(t,net,out));log('done',13,13)

def compare(a,b0,den,f):return flow.prev.ratio(a-b0,den,f)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];N=len(rows);fam=np.array([u['family'] for u in rows])
    need(q==read(D/'questions.json'),'input')
    parts=relay.partners(rows);old=dict(np.load(relay.D/'sets.npz'))
    arr=dict(np.load(D/'block34.npz'));raw=np.load(D/'scores.npy')
    oldraw=np.load(exp.D/'scores.npy');oldarr=np.load(exp.D/'block34.npz')
    for i,j in [(0,0),(1,0)]+[(loc(tag),exp.loc(tag)) for tag in TAGS]:
        need(np.array_equal(raw[:,i,:15],oldraw[:,j,:15]),'readout parity')
        for k in ['gate','up','z']:need(np.array_equal(arr[k][:,i],oldarr[k][:,j]),k)
    need(np.isfinite(raw).all(),'finite')
    y=center(raw);effect=y-y[:,:1];pick=b.color(raw.reshape(-1,16),q).reshape(N,-1)
    changed=pick!=pick[:,:1]
    g,u,z=[f64(arr[k]) for k in ['gate','up','z']]
    strict=np.array([v['strict'] for v in lines(exp.D)])
    stats=[];rep={}
    for r,tag in enumerate(TAGS):
        i=loc(tag);base0=effect[:,i];den=(u[:,i]-u[:,0])**2
        shift={k:u[:,loc(tag,k)]-u[:,i] for k in MODES}
        power={k:v**2 for k,v in shift.items()}
        ref=power['self32'];report=rep[tag]={};summary=report['predict']={}
        for j,key in enumerate(MODES):
            a=loc(tag,key);delta=shift[key];x=old['changes'][r,:,j]
            R=compare(power[key],(delta-x)**2,power[key],fam)
            fix=compare(den,(u[:,a]-u[:,0])**2,den,fam)
            color=flow.alignment(base0-effect[:,a],base0,fam)
            summary[key]=R
            stats.append(dict(span=tag,arm=key,rms=float(np.sqrt(power[key].mean())),R=R[0],lo=R[1],hi=R[2],
                recovery=fix[0],color=color[0],lost=int((changed[:,a]&strict).sum()),
                rescued=int((changed[:,i]&~changed[:,a]&strict).sum()),new=int((~changed[:,i]&changed[:,a]&strict).sum())))
        control={k:compare(ref,2*power[k],ref,fam) for k in ['activation','gradient','random']}
        report['controls']=control
        report['strong']=bool(min(summary[k][0] for k in ['single','self32'])>.25 and all(v[1]>0 for v in control.values()))
        ff=np.array([x['field']=='flower' for x in rows])
        specific={}
        for k,a,b0 in [('alt','other_name','other_neighbor'),('same','self32','neighbor'),('organ','self32','other_organ')]:
            specific[k]=compare(power[a][ff],power[b0][ff],ref[ff],fam[ff])
        report['specificity']=specific
        report['specific']=bool(all(v[0]>.1 and v[1]>0 for v in specific.values()))
        freq=np.bincount(old['single'][r,:,0],minlength=17408)
        report['unit']=dict(n=int((freq>0).sum()),top=int(freq.argmax()),count=int(freq.max()))
        report['agreement']={k:int((old['single'][r,:,0]==old['single'][r,idx,0]).sum()) for k,idx in parts.items()}
    tab=[dict(id=v['case_id'],name=v['noun'],taxon=v['taxon'],field=v['field'],strict=bool(strict[i]),choices=pick[i].tolist(),
              up=u[i].tolist(),z=z[i].tolist(),top=old['single'][:,i,0].tolist()) for i,v in enumerate(rows)]
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
