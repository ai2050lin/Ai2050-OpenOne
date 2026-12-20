"""Exact natural V operands and normalized contributions of name-token residual increments."""
from p4489_common import *
ROOT=BASE/'span';D=ROOT/'local';PF=ROOT/'preflight.json'
BANDS=[(0,5),(5,13),(13,20),(20,28),(28,30)]
KEYS=['embed']+[f'{k}{l}' for l,r in BANDS for k in ('att','mlp')]
def design():
    return protocol(__file__,'span','复算 4926 个物名词片的 V 来源',
        '冻结自然 RMS 增益，分段残差写入可重建物名 V，并量化 B5–12 MLP 对同属差的线性贡献。',
        '只采 P4488 缺少的原生 V 输入和增量。输入按前缀去重。按真实投影权重拆分物名端嵌入、注意力和 MLP。',
        'Old records, no layer selection. B0..4,5..12,13..19,20..27,28..29 windows, last only on B30. '
        'All V values on both names and parts must match P4488 native BF16 exactly. Telescoping increments '
        'at observed mid-residual include addition rounding. Project with fixed natural RMS denominator, norm '
        'weight and V row; relative L2 replay error vs native <1% for sum and FP32 direct, both heads. '
        'Preserve flattened native inputs, V and O, source projections, scale and token identities. '
        'Discovery only. Natural-path decomposition does not estimate intervention or earlier predictability. '
        'CUDA 2700s 192MiB disk.',dict(keys=KEYS,windows=[list(x) for x in BANDS]),gpu=True)
def prior():parent_check()
def run(q,s):
    keep,ix,si,pos=slots(q)
    rows=q['cases'];reg=paths.role(rows);sel=np.where((reg==2)&(np.arange(TOTAL)[:,None]%8<4))
    need(np.array_equal(keep[si],sel[0]) and len(si)==4926,'flat order')
    np.savez(D/'slots.npz',keep=keep,ix=ix,si=si,pos=pos,physical=sel[1],
             ids=np.array([rows[j]['ids'][rows[j]['spans']['N'][k]] for j,k in zip(keep[si],pos)]))
    save(D/'source.json',dict(grid=digest(q),parent=REF))
    t,old,log=runner(D)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);need(net.G==5,'grouping')
        states=[];meta=[]
        for i in range(0,TOTAL,8):
            x,m,r,_=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((m,r))
        rid=t.tensor(sel[0],device='cuda');col=t.tensor(sel[1],device='cuda')
        def pick(xs):return t.cat(xs,0)[rid,col]
        inc=t.zeros((len(KEYS),len(si),5120),device='cuda',dtype=t.float)
        inc[0]=pick(states).float()
        for l in range(31):
            disk(D)
            with net.block(l) as layer:
                if l in HEAD:
                    a=layer.self_attn;h0=HEAD[l];j=h0//net.G;c=slice(128*j,128*(j+1));o=slice(128*h0,128*(h0+1))
                    ln=layer.input_layernorm
                    need(a.v_proj.bias is None,'V bias')
                    z=pick(states)
                    x=ln(z)
                    gw=ln.weight;V=a.v_proj.weight[c];O=a.o_proj.weight[:,o]
                    raw=pick([a.v_proj(ln(y))[:,:,c] for y in states])
                    ref=t.from_numpy(np.load(rec.D/f'head{l}.npz')['v'][keep[si],pos].copy()).view(t.bfloat16).cuda()
                    need(t.equal(raw,ref),'native')
                    norm=t.rsqrt(z.float().square().mean(-1,keepdim=True)+ln.variance_epsilon)
                    err=(inc.sum(0)-z.float()).abs().max().item()
                    need(err<.005,'sum')
                    basis=V.float()*gw.float()[None]
                    pieces=t.matmul(inc,basis.T)*norm
                    np.savez(D/f'b{l}.npz',V=old.bits(V),O=old.bits(O),norm=norm.cpu().numpy(),
                        gamma=old.bits(gw),x=old.bits(x),raw=old.bits(raw),pieces=pieces.cpu().numpy(),
                        telescoping=err,epsilon=float(ln.variance_epsilon),start=j*128,output_start=h0*128)
                    del z,x,ref,basis,pieces
                if l<30:
                    a0=next(i for i,(a1,a2) in enumerate(BANDS) if a1<=l<a2)
                    mid=[]
                    def grab(_,args):mid.append(args[0])
                    before=pick(states).float()
                    with layer.post_attention_layernorm.register_forward_pre_hook(grab):
                        for j,(m,r) in enumerate(meta):
                            states[j]=old.apply(layer,states[j],m,r)
                    between=pick(mid).float();mid.clear()
                    inc[2*a0+1]+=between-before
                    inc[2*a0+2]+=pick(states).float()-between
            if l%3==0 or l>=27:log('B'+str(l),l+1,31)
def err(a,b0):return float(np.linalg.norm(a-b0)/np.linalg.norm(b0))
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    p=slots(q);keep,ix,si,pos=p;meta=np.load(D/'slots.npz')
    for k,a in zip(['keep','ix','si','pos'],p):need(np.array_equal(a,meta[k]),k)
    out={};tab=[]
    for l in HEAD:
        a=np.load(D/f'b{l}.npz');raw=f64(a['raw']);v=f64(a['V']);x=f64(a['x'])
        rec0=inflate(a['raw'],q)
        need(np.array_equal(rec0,np.load(rec.D/f'head{l}.npz')['v']),'both parts')
        direct=x@v.T;proj=a['pieces'].astype(float).sum(0)
        m=err(direct,raw);n=err(proj,raw)
        need(max(m,n)<.01 and np.isfinite(proj).all(),'rel err')
        out[str(l)]=dict(direct=m,projected=n,start=int(a['start']),output_start=int(a['output_start']),
                  telescoping=float(a['telescoping']),tokens=len(si))
        for j in range(128):
            tab.append(dict(block=l,head=HEAD[l],value_row=int(a['start'])+j,output_col=int(a['output_start'])+j,
                            Vnorm=float(np.linalg.norm(v[j])),Onorm=float(np.linalg.norm(f64(a['O'][:,j]))),
                            direct=float(np.linalg.norm(direct[:,j]-raw[:,j])),projected=float(np.linalg.norm(proj[:,j]-raw[:,j]))))
    return out,tab,[]
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
