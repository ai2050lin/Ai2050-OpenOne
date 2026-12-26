"""Amplitude-controlled secondary experiment, prescribed after Qwen raw outcomes."""
from p4665_plan import *
import sys
import p4612_base as runner
from p4609_stream import t
import p4609_stream as s
from p4664_run import capture,advance
modes=['alias','peerX','farX']
memo="""# P4665 等幅补充
在看过 Qwen 全剂量结果后设计，探索性排除幅度解释。两模型分别固定 usual 受体，真异名、同类他物异名、跨类他物异名。第 8–12 块每一物名词片用其对天然受体 V 之差，三供体取共同最小范数，保持差向量方向，钳制到天然受体 V 加缩短的差，禁止放大。第四臂打乱真异名差的通道（固定随机排列），只作尺度控制。另设自换与全量真异名校验。三臂等幅偏差、重放误差 <.005。若真异名优势消失，只保留原始差异；若仍有优势，说明作用与方向相关。V 后注意力和输出实际幅度不强行匹配。保留各层幅度和方向选择，不明示概念唯一性。"""
@t.no_grad()
def run():
    s.init_scores()
    doc=read(B/(s.tag+'.json'))
    rows=doc['rows']
    arms=doc['arms']
    take=[[i for i,a in enumerate(arms) if a['mode']==m]for m in modes]
    rec=[arms[j]['rec'] for j in take[0]]
    assert all(rec==[arms[j]['rec'] for j in line]for line in take)
    donor=[[arms[j]['donor'] for j in line] for line in take]
    ids=sorted(set(rec+sum(donor,[])))
    mapping={j:i for i,j in enumerate(ids)}
    rr=t.tensor([mapping[i] for i in rec],device='cuda')
    dd=t.tensor([[mapping[i] for i in line] for line in donor],device='cuda')
    x,last=runner.inputs([rows[i]['ids'] for i in ids])
    mask=s.span([rows[i] for i in ids])[rr]
    assert all(rows[j]['frame']==0 for j in ids)
    for k in range(8):s.fwd(x,k,48)
    s.log('B7',20)
    y=x[rr].repeat(6,1,1)
    norms=[]
    audit=[]
    perms=[]
    for k in range(8,13):
        with s.layers(k) as (layer,):
            bank=capture(layer,x,'v')['v']
            original=bank[rr]
            diff=bank[dd]-original
            sizes=diff.norm(dim=-1,keepdim=True)
            common=sizes.amin(0)
            matched=diff*(common/sizes.clamp_min(1e-10))
            rand=t.randperm(diff.shape[-1],device='cuda')
            perms.append(rand.cpu().numpy())
            variants=t.cat([matched,matched[0:1,...,rand]],0)
            audit.append(float(((variants.norm(dim=-1)-common[...,0]).abs()*mask).max()))
            norms.append((sizes[...,0]*mask).cpu().numpy())
            patches=t.cat([(variants+original).flatten(0,1),original,bank[dd[0]]])
            isname=mask.repeat(6,1)
            for j,chunk in enumerate(y.split(48)):
                sl=slice(j*48,(j+1)*48)
                def replace(mod,args,v):return t.where(isname[sl,:,None],patches[sl],v)
                hook=layer.self_attn.v_proj.register_forward_hook(replace)
                try:chunk.copy_(s.block(layer,chunk))
                finally:hook.remove()
        s.log('match B'+str(k),20+(k-7)*4)
    for k in range(13,40):
        s.fwd(y,k,48)
        if k%4==0:s.log('late B'+str(k),40+int(58*(k-12)/27))
    scores=s.score(y,last[rr].repeat(6)).view(6,len(rr),11).cpu().numpy()
    f=B/(s.tag[0]+'1')/'scores.npz'
    assert sha(f)==read(f.parent/'done.json')[f.name]
    base=np.load(f)
    clean=base['clean'][rec]
    errors=dict(norm=max(audit),clean=float(abs(scores[4]-clean).max()),alias=float(abs(scores[5]-base['y'][0,take[0]]).max()))
    write(s.out/'checks.json',errors)
    assert np.isfinite(scores).all() and max(errors.values())<.005
    np.savez(s.out/'equal.npz',scores=scores,norms=norms,perms=perms,mask=mask.cpu().numpy(),clean=clean)
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        check_write(B,1<<29)
        assert not (B/'extra.json').exists()
        (B/'equal.md').write_text(memo,'utf8')
        files=[Path(__file__),B/'equal.md',code/'p4664_run.py',B/'seal.json']
        write(B/'extra.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:
        for f,h in {**read(B/'seal.json'),**read(B/'extra.json')}.items():assert sha(ROOT/f)==h
        runner.B=B
        runner.start(run)
