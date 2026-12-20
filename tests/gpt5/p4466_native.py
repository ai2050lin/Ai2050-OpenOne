"""Local BF16 output checks only. No changes to a model object, no downstream generation."""
import p4466_run as b,p4466_address as a,p4466_measure as ev,p4466_capacity as c
from p4466_run import BASE,HERE,src,u,k,need,np,read,save,file_sha,HUES,f64,parent
ROOT=BASE/'native'
PF=ROOT/'preflight.json'
D=ROOT/'local'
NAMES=['one_dense','one_path','two_path','eight_path','exposed_all','capacity']
WAYS=['merge','split']
RULE=('P4466 numerical stress on fixed natural inputs, no new model inference. Same unedited '
 'BF16 W and original products Z. Test rank-one edits locally for all 46 targets. Last two '
 'candidates are exposed diagnostics. Direction d=gamma*(purple minus mean of ten other '
 'unembedding rows) using single lowercase tokens with no space, gray spelling. Set u=4*r*d/(d.d) '
 'where r is median RMS of 256 pilot end states, hs40 before norm. This is a scale convention only. '
 'Compare BF16(BF16(W + u a^T) z) against original BF16 Wz. Also test adding u(a^T z) in FP32 to '
 'original rounded product and rounding to BF16. Batch sizes multiples of 512. Validate original '
 'final post-attention residual plus Wz against all 2048 native hs35 bitwise. Signed responses '
 'are projection onto u divided by ||u||^2. Damage is L2 of entire local change divided by ||u||. '
 'Same criterion min8>=.50 and max all other finals and all prefixes <=.10*min8. '
 'No color or endpoint conclusions. Measure signed and norm leakage separately. No answer routing. '
 'CUDA>=8GiB free, host>=7GiB, disk 2GiB, 1800s.')
def weights(q):
    import torch as t
    from tokenizers import Tokenizer
    from safetensors import safe_open
    def path(name):
        p=parent.MDL/name
        need(file_sha(p)==q['snapshot']['hashes'][name],name)
        return p
    tok=Tokenizer.from_file(str(path('tokenizer.json')))
    ids=[]
    for x,y in zip(HUES,q['design']['choices'],strict=True):
        i,=tok.encode(x,add_special_tokens=False).ids
        need(i in y and tok.decode([i])==x,'token')
        ids.append(i)
    wm=read(path('model.safetensors.index.json'))['weight_map']
    def load(name):
        with safe_open(str(path(wm[name])),framework='pt',device='cpu') as z:
            m=z.get_tensor(name)
            need(m.dtype==t.bfloat16,name)
            return (m[ids] if name=='lm_head.weight' else m).cuda()
    U=load('lm_head.weight').double()
    gamma=load('model.norm.weight').double()
    W=load('model.layers.34.mlp.down_proj.weight')
    need(tuple(W.shape)==(5120,17408) and ids[7]==56507,'identity')
    d=gamma*(U[7]-U[[i for i in range(11) if i!=7]].mean(0))
    rms=float(np.median(np.sqrt((f64(u.state(40)[:256,1])**2).mean(1))))
    delta=(4*rms*d/d.square().sum()).float()
    return W,delta,dict(rms=rms,ids=ids,norm_u=float(delta.norm()),norm_W=float(W.float().norm()),
                      scale=float(delta.double()@d/rms))
def bank():
    with np.load(a.D/'keys.npz') as f:return {x:(f[x] if x!='capacity' else np.load(c.D/'keys.npy')) for x in NAMES}
PARENT='7db66c03bdefdaebcf286c8eb94a0a8abe6c3839042ee4c4a1a8e631fdd28ade'
def design():
    return b.make(__file__,[HERE/'p4466_address.py',HERE/'p4466_measure.py',HERE/'p4466_capacity.py'],
          'P4466 固定输入的 B34 原生精度合并损失与分开计算对照',
          '可行地址在 BF16 写入后仍满足局部 10% 保护上限。','等幅固定输出方向，区分投影泄漏与全向量改变量，比较合并和分开计算。',
          RULE,'native','Fixed saved products, BF16 linear operator only.',
          dict(parent_capacity=PARENT,arms=NAMES,methods=WAYS),True)
def prior():
    c.prior();b.prior(c)
    need(file_sha(c.D/'index.json')==PARENT,'prior')
def compute(q,s):
    import torch as t
    from torch.nn.functional import linear,pad
    log=a.loggers(D,1800)
    W,delta,meta=weights(q)
    Z=a.inputs()
    n=len(Z)
    Z=pad(Z,(0,0,0,(-n)%512))
    Z32=Z.float()
    def product(matrix):
        return t.cat([linear(xx,matrix) for xx in Z.split(512)])
    baseline=product(W)
    post=t.from_numpy(u.source('B34','post')).view(t.bfloat16).cuda()
    old=(post+baseline[:2048]).view(t.uint16).cpu().numpy()
    need(np.array_equal(old,u.state(35)[:,1]),'residual endpoint')
    meta.update(n=n,checked=len(old))
    save(D/'conditions.json',meta)
    np.save(D/'direction.npy',delta.cpu().numpy())
    log('old',1,277)
    scale=delta.norm()
    unit=delta/scale
    def stats(now):
        x=now.float().sub_(baseline)
        return t.stack([(x@unit)/scale,x.norm(dim=1)/scale],1)[:n]
    base=W.float()
    table={}
    count=1
    for name,array in bank().items():
        A=t.from_numpy(array).cuda().float()
        response=A@Z32.T
        values=[]
        for row,y in zip(A,response,strict=True):
            changed=t.addr(base,delta,row).bfloat16()
            merged=product(changed)
            x=stats(merged)
            split=t.addr(baseline.float(),y,delta).bfloat16()
            z=stats(split)
            values.append(t.stack([x,z]))
            del changed,merged,split
            count+=1
            if count%10==0:log(name,count,277)
        table[name]=t.stack(values).cpu().numpy()
    np.savez(D/'readouts.npz',**table)
    log('done',count,277)
def score(q,s,first):
    ix=np.load(k.D/'prefix_map.npy')
    table=[];groups=[]
    meta=read(D/'conditions.json')
    need(abs(meta['scale']-4)<1e-5 and meta['checked']==2048,'direction')
    with np.load(D/'readouts.npz') as measurements:
        for name,A in bank().items():
            values=measurements[name]
            need(np.isfinite(values).all() and values.shape==(46,2,meta['n'],2),'response')
            for j,way in enumerate(WAYS):
                v=values[:,j,:,0].astype(float);mag=values[:,j,:,1].astype(float)
                need(np.max(np.abs(v)-mag)<1e-4,'projection')
                args=(q,s,name if name!='capacity' else 'exposed_all',v)
                rows,g=ev.panel(*args,mag,ix,np.linalg.norm(A,axis=1))
                proj,other=ev.panel(*args,np.abs(v),ix,np.linalg.norm(A,axis=1))
                label=name+'_'+way
                for x,y in zip(rows,proj,strict=True):
                    x.update(label=label,projected_final=y['final_max'],projected_pre=y['prefix_max'],
                             projected_pass=y['pass_all'],relative=x['key_norm']*meta['norm_u']/meta['norm_W'])
                g.update(label=label,projected_final=other['final_max'],projected_pre=other['prefix_max'],
                         projected_pass=other['pass_all'],projected_pairs=other['pass_all_pairs'],
                         relative=g['key_norm']*meta['norm_u']/meta['norm_W'])
                table+=rows;groups.append(g)
    return dict(scope='BF16 fixed-input linear check, no downstream effects.',groups=groups,meta=meta),table,groups
if __name__=='__main__':b.execute(src.arguments(),ROOT,design,compute,score,prior,True,2)
