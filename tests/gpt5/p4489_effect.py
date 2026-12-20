"""Controlled deletion of source terms and weight contributions at the terminal V-to-O edge."""
from p4489_small import *
import p4489_rank as rank
ROOT=BASE/'effect';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='3878e1bc845e52ea8b00156680a1fd9b7131ec310fa20551acfaaaf0fc20ee8e'
ROT=['mlp','att','pre','late','row','coord','scalar','m5','b20','end','rest']
ARMS=['base','self','v']+rank.GROUPS+['roll_'+k for k in ROT]+['mlp_end','mlp_other','prefix_only']
L=len(ARMS);idx=ARMS.index
def prior():
    rank.prior();checkmod(rank,PAR)
    need(file_sha(rank.D/'locked.npy')==read(rank.D/'conclusion.json')['locked'],'lock')
def design():
    return protocol(__file__,'effect','在真实颜色读出上消去已分解的 V 信息',
        '按物名侧残差来源抽出的 MLP 部分可以同时重现单问和同属个体交互，但少量行列不稳定。',
        '固定两个头及邻头的其余读入，目标头按锁定的 V 分量扣除。旧单题内容替换作为真实干预参照，做等幅循环错位、强度、随机和原生行列对照。',
        'Current old diagnostic motivated by rank. P4488 V-only intervention through final scores is the target. '
        'Pin both selected heads and their adjacent heads. Recompute all intervening downstream states. '
        'Full native intervention and base/self exact through top-2 logits, FP32 combined delta vs native '
        'R>.995. MLP candidate must reach R>.10 and gain>=.05 lower>0 vs zero, attention, and rotated '
        'candidate on both single and double contrasts in both frames. Same thresholds vs strength, random, '
        'zero and rotated per native candidate; rotation dose .95..1.05 aggregated BF16. Scalar when '
        'dose fails descriptive only. Other arms including split MLP by last piece, constant attention '
        'profile and B34/9998 diagnostic. 4000 family draws seed4475. No parameter change. CUDA 2700s 72MiB.',
        dict(parent=PAR,arms=ARMS,lock=file_sha(rank.D/'locked.npy')),['p4489_rank.py'],True)
def changes(q,l,locked):
    a=packet(l,q);z=np.load(span.D/f'b{l}.npz')
    raw=f64(z['raw']);v=z['pieces'][2::2].astype(float).sum(0)
    W,pi,V,T,m,m0,Q=a
    e=rank.operator(q,a,True)(v)[DEV:]
    arr={k:locked[idx0,list(HEAD).index(l)] for idx0,k in enumerate(rank.GROUPS)}
    arr.update(mlp_end=e,mlp_other=arr['mlp']-e,prefix_only=(np.einsum('ij,ijk->ik',pi[:,0],V-T)*m0[:,:1])[DEV:])
    for k in ROT:arr['roll_'+k]=np.roll(arr[k],1,axis=-1)
    return np.stack([arr[k] for k in ARMS[3:]]).astype(np.float32)
@threadpool_limits.wrap(limits=4)
def run(q,s):
    save(D/'source.json',dict(reference=REF,grid=digest(q)))
    t,old,log=runner(D);rows=q['cases'][DEV:]
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];ii=t.arange(8,device='cuda')
        reg=t.tensor(paths.role(rows),device='cuda')
        part=t.tensor([int(v['field']=='fruit') for v in rows],device='cuda')
        form=t.tensor([int(v['name']=='common') for v in rows],device='cuda')
        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        locked=np.load(rank.D/'locked.npy',mmap_mode='r')
        for l in range(40):
            disk(D);keep={}
            def store(k,v):keep.setdefault(k,[]).append(v.contiguous().clone())
            if l in HEAD:
                factors=fact.prepared(q,l,t)
                d=t.tensor(changes(q,l,locked),device='cuda')
            with net.block(l) as layer:
                ml=layer.mlp;att=layer.self_attn
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<28:
                        if l==27:ends.append(states[j][:,-1][None].expand(L,-1,-1).contiguous())
                        continue
                    Y=ends[j]
                    Q,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1);v=kv(V,v1)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        h0=HEAD[l];sl=slice(h0*128,(h0+1)*128);adj=slice((h0+1)*128,(h0+2)*128)
                        tmp=heads[0:1].expand(fact.L,-1,-1).clone()
                        fact.intervene(t,tmp,l,ix,factors,K,V,Q,att,reg[ix],lambda *a:None)
                        H=heads[0,:,sl].float()
                        heads[1:,:,adj]=heads[0,:,adj].clone()
                        heads[1,:,sl]=H;heads[2,:,sl]=tmp[fact.idx('v'),:,sl]
                        heads[3:,:,sl]=H-d[:,ix]
                        store('dose',(heads[:,:,sl].float()-H).square().sum(2).T)
                    pre0=pack(Y)+att.o_proj(pack(heads))
                    mid=layer.post_attention_layernorm(pre0)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        store('z',z[:,:L,9998]);M=ml.down_proj(z)
                    else:M=ml(mid)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'base')
                if keep:np.savez(D/f'b{l}.npz',**{k:old.bits(t.cat(v)) if k=='z' else t.cat(v).cpu().numpy() for k,v in keep.items()})
            if l%3==0 or l>=27:log('B'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous()
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)
def evaluate(y,f,dose):
    v={k:y[:,0]-y[:,j] for j,k in enumerate(ARMS)}
    target=v['v'];out={}
    for k,x in v.items():
        a=stats(target,x,v['base'],f)
        out[k]=dict(R=a['record']['R'],I=a['interaction']['R'],proj=projection(target,x,f),
            rms=float(np.sqrt(dose[idx(k)]/dose[2])))
        if k in ROT:
            out[k]['rotation']=float(np.sqrt(dose[idx('roll_'+k)]/max(dose[idx(k)],1e-20)))
    for k,controls in [('row',['strong','random']),('coord',['energy','noise']),('scalar',['magnitude','random_weight']),
                       ('mlp',['att'])]:
        r=out[k];r['tests']={key:stats(target,v[k],v[key],f) for key in controls+['roll_'+k,'base']}
        r['passed']=.95<=r['rotation']<=1.05 and all(l['passed'] for s in r['tests'].values() for l in s.values())
    return out
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    raw=np.load(D/'scores.npy');ref=np.load(fact.D/'scores.npy')
    for k in ['base','self','v']:
        need(np.array_equal(raw[:,idx(k),:15],ref[:,fact.idx(k),:15]),'parity '+k)
    y=center(raw);pick=b.color(raw.reshape(-1,16),q).reshape(-1,L)
    z=f64(np.load(D/'b34.npz')['z'])[:,:,None]
    dose=sum(np.load(D/f'b{l}.npz')['dose'].astype(float) for l in HEAD)
    rep={};stats0=[];table=[];f=fam(q)
    for j,name in enumerate(['card','profile']):
        ix=slice(j*HOLD,(j+1)*HOLD)
        r=evaluate(y[ix],f,dose[ix].sum(0))
        need(min(r['full']['R'][0],r['full']['I'][0])>.995,'precision')
        rep[name]=r
        for k,d in r.items():
            i=idx(k);u=pick[ix,i]
            a=z[ix,0]-z[ix,2];v=z[ix,0]-z[ix,i]
            stats0.append(dict(frame=name,arm=k,R=d['R'][0],I=d['I'][0],proj=d['proj']['record'][0],
                  paired=d['proj']['interaction'][0],rms=d['rms'],changed=int((u!=pick[ix,0]).sum()),
                  vs_v=int((u!=pick[ix,2]).sum()),unit=fitstat(a,v,v*0,f)['R'][0]))
    for i,row in enumerate(q['cases'][DEV:]):
        table.append(dict(case=row['case_id'],noun=row['noun'],field=row['field'],**{k:int(pick[i,j]) for j,k in enumerate(ARMS)}))
    return rep,table,stats0
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
