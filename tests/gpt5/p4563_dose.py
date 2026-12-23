"""Fixed B0 post-O matched interventions, no use of labels. Compare true directions to an isotropic one."""
from p4563_base import *
def run(p,d):
    rows=read(D/'material/local/bank.json')['rows']
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        blocks,m,rot=packed(t,net,old,rows)
        ii=t.arange(8,device='cuda');measure=[]
        log('ready',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,b in enumerate(blocks):
                    states,k,_=b
                    if l>0:
                        for idx,x in enumerate(states):states[idx]=old.apply(layer,pad(t,x),m,rot)[:,:x.shape[1]].contiguous()
                        continue
                    w=states.shape[1];h=pad(t,states)
                    qkv=net.qkv(layer,h,rot)
                    F=masked_output(t,layer,*qkv,m)
                    G=masked_output(t,layer,*qkv,maskset(t,k,m)[1])
                    base=project(F,layer);z=h+base
                    def finish0(t0):return t0+layer.mlp(layer.post_attention_layernorm(t0))
                    clean=finish0(z)
                    if j==0:require(t.equal(clean,old.apply(layer,h,m,rot)),'self')
                    deltas=[]
                    for heads in [[14,10],[18,12]]:
                        xx=F.clone();xx[:,heads]=G[:,heads]
                        deltas.append(project(xx,layer).float()-base.float())
                    def mag(x):return x.norm(dim=-1,keepdim=True)
                    target=t.minimum(*map(mag,deltas))
                    deltas.append(t.randn_like(deltas[0]))
                    change=[v*(target/mag(v).clamp_min(1.e-15))for v in deltas]
                    activations=[(base.float()+v).bfloat16()for v in change]
                    measure.append(t.stack([u.square().sum((1,2))for u in [target,*[mag(z)for z in change],*[(z.float()-base.float())for z in activations]]],-1))
                    b[0]=[y[:,:w].contiguous()for y in [clean,*[finish0(h+u)for u in activations]]]
                log('B'+str(l),l+1,41)
        h=t.cat([t.stack([x[ii,k[:,7]]for x in states],1)for states,k,_ in blocks])
        del blocks
        score=p56.score56(t,net,h,log);power=t.cat(measure).cpu().numpy()
        log('saving',41,41);np.savez(d/'field.npz',score=score,power=power)
        require(np.array_equal(score[:,0],field('capture')['score'][:,0]),'F')
        require(np.allclose(power[:,:4],power[:,:1],atol=1e-6,rtol=1e-5),'dose')
        require((score[power[:,0]==0]==score[power[:,0]==0,:1]).all(),'zero')
        require(np.isfinite(score).all()and np.isfinite(power).all(),'finite')
if __name__=='__main__':
    spec=dict(SPEC,arms=['F','B0matched','B0active','B0random'],budgetMiB=128,cuda=True,
        method='Natural B0 O output. Delta for removing only earlier name edges at H14/10 vs H18/12. Scale per query to min L2 norm of both in FP32. Apply at O output before residual with BF16 rounding; independent standard normal projected to same L2. One random draw per token per row seed 4563. Other layers live. No effects for single-token names.',
        criteria='F bit and nulls. Report rounding energy ratio by panel, >3 percent relative mismatch disqualifies affected comparison. On F-correct multi-piece prompts compare squared centered 11-score displacement versus both controls. Resample species families for plants and objects for other panels, report stratified. Also losses on correct answers. Require lower bounds >0 vs both to prioritize pair. No semantic uniqueness from this.')
    gpu(protocol('dose',spec,['dose'],['material','capture']),run)
