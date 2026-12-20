"""Post-hoc constrained dose control. Preserve layer proportions of the donor vector. No rescaling up."""
import p4524_base
import p4530_base as core
from p4540_check import *
import p4540_cuda as fast
import traceback
DESC=dict(purpose='Sensitivity to unequal dosage. Only one natural mutual pair had all four cells dose matched on both sides. Explicitly equalize the four conditions without seeing their perturbed outputs. No new layer/dose search. Secondary only, cannot upgrade original preregistration.',
    rule='For each recipient obtain 3 clean donor products minus receiver natural products on H and F without any later patches. Multiply coordinates by corresponding down-column norms. Attenuate each vector to shortest of all 4 per recipient. Add scaled increments at actual product sites, recomputing downstream. Different estimand from absolute clamping. Zero target excluded from matched result. Track realized BF16 down-projection changes in quadrature and relative tolerance 5%.',
    effect='Family bootstrap on paired contrast (peer minus alt distance under H) minus same under F. Report each direction and >0.10 both directions all register/orders, including realized dose qualification. No new held or edit claim.')
NAMES=['F','H','Halt','Hpeer','Falt','Fpeer','HaltPin','HpeerPin','FaltPin','FpeerPin']
def execute(X,d,ids):
    from safetensors import safe_open
    p=X['p'];D=X['detail']
    t,old,log=core.gpu_entry(d,seconds=1800)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        q=read(source(4531,'material','questions.json'));n=len(ids);I=np.r_[ids,ids[:(-n)%8]]
        power=check_phase(.05,len(set(p['items'][i]['subject']for i in ids)),p_d=.20)
        require(power['pass'] and read(R/'advance.json')['rescue']['estimatedClusterPower']>=.8,'diagnostic size')
        norms=[];changes=[];pins=[]
        for l,k in Z.items():
            key=f'model.layers.{l}.mlp.down_proj.weight'
            with safe_open(net.folder/net.index[key],framework='pt',device='cpu')as f:
                norm=f.get_tensor(key)[:,k].float().norm().item()
            norms.append(norm)
            donor=t.from_numpy(D[f'clean{l}'][I,1:3].copy()).view(t.bfloat16).float().numpy()
            receiver=D[f'L{l}_0'][I,:2]
            changes.append(np.concatenate([donor-receiver[:,1:2],donor-receiver[:,0:1]],1))
            pins.append(donor)
        shifts=np.stack(changes,2);dose=np.linalg.norm(shifts*np.array(norms),axis=2)
        floor=dose.min(1)
        delta=(shifts*(floor[:,None]/np.maximum(1.e-12,dose))[:,:,None]).astype(np.float32)
        require(np.allclose(np.linalg.norm(delta*np.array(norms),axis=2),floor[:,None],atol=1.e-5),'scale')
        np.savez(d/'target.npz',indices=ids,norm=norms,source=shifts[:n],before=dose[:n],target=floor[:n],delta=delta[:n])
        delta=t.from_numpy(delta).cuda();pins=t.from_numpy(np.stack(pins,2)).cuda()
        hs=[];pos=[];ii=t.arange(8,device='cuda')
        for j in range(0,len(I),8):
            rows=[q[p['items'][a]['qid']]for a in I[j:j+8]]
            b=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids'])))for v in rows]
            x,mask,rot,k=old.inputs(net,b);hs.append(x);pos.append(k[:,-1])
        local=[];stepDose=[]
        for l in range(40):
            check_write(d,2*2**30)
            with net.block(l)as layer:
                if l==28:ends=[x[ii,k,None,:].repeat(1,32,1) for x,k in zip(hs,pos)]
                batch=[];dz=[]
                for j,x in enumerate(hs):
                    last=pos[j];U=old.apply(layer,x,mask,rot)
                    if l>=28:
                        E=ends[j]
                        h=fast.terminal(t,net,layer,E,x,mask,rot,last)
                        if l in HEAD:
                            a=HEAD[l]*128;h[:,[1,2,3,6,7],a:a+128]=0
                        x1=E+layer.self_attn.o_proj(fast.packed(t,h))[:,:32]
                        ml=layer.mlp;u=layer.post_attention_layernorm(fast.packed(t,x1))
                        if l in Z:
                            k=Z[l];sl=slice(8*j,8*j+8)
                            z=ml.act_fn(ml.gate_proj(u))*ml.up_proj(u)
                            base=ml.down_proj(z)[:,2:6].float()
                            src=z[:,2:6,k].float()
                            z[:,2:6,k]=src+delta[sl,:,l-31]
                            dz.append(z[:,2:6,k].float()-src)
                            z[:,6:10,k]=pins[sl,:,l-31].repeat(1,2)
                            out=ml.down_proj(z)
                            batch.append((out[:,2:6].float()-base).norm(dim=2))
                        else:out=ml(u)
                        ends[j]=x1+out[:,:32]
                        require(t.equal(ends[j][:,0],U[ii,last]),'replay')
                    hs[j]=U
                if l in Z:
                    local.append(t.cat(batch).cpu().numpy()[:n]);stepDose.append(t.cat(dz).cpu().numpy()[:n])
                if l%4==0 or l>=27:log('B'+str(l),l+1,41)
        del hs
        ref=np.load(X['d']/'h40.npy',mmap_mode='r')
        e=t.cat(ends)[:n,:10].contiguous();raw=old.bits(e)
        for i,k in [(0,0),(1,1),(6,14),(7,15),(8,19),(9,20)]:
            require(np.array_equal(raw[:,i],ref[ids,k]),'full arm '+str(k))
        np.savez(d/'output.npz',h40=raw,actual=np.stack(local,2),zshift=np.stack(stepDose,2))
        outputs=[]
        for a in e.reshape(-1,5120).split(64):
            rawlogits=net.logits(t.nn.functional.pad(a,(0,0,0,64-len(a))))[:len(a)].float()
            group=t.stack([t.logsumexp(rawlogits[:,j],1)for j in net.hues],1)
            v,k=rawlogits.topk(2,1)
            outputs.append(t.cat([group,k.float(),v],1).cpu().numpy())
        np.save(d/'scores.npy',np.concatenate(outputs).reshape(n,10,15))
        log('done',41,41)
def main():
    X=getdata('eval');base=X['p'];rows=np.flatnonzero(same(X));root=R/sys.argv[1];d=root/'local'
    require(len(rows)==2868 and not root.exists(),'matched roster')
    check_write(root,2*2**30);d.mkdir(parents=True)
    p=dict(spec=DESC,parent=sha(X['d']/'index.json'),provenance=base['provenance'],names=NAMES,
           script=sha(Path(__file__)),engine=sha(HERE/'p4540_cuda.py'),prior=sha(R/'pairs/summary.json'),rows=rows.tolist())
    save(root/'offline_plan.json',p)
    ix=dict(plan=sha(root/'offline_plan.json'),provenance=base['provenance'],start=now())
    try:
        with core.GpuLease(),threadpool_limits(limits=3):
            os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
            execute(X,d,rows)
        ix.update(state='completed')
    except BaseException:
        ix.update(state='failed',error=traceback.format_exc());raise
    finally:
        ix.update(end=now(),files={v.name:sha(v)for v in d.iterdir() if v.name!='index.json'})
        save(d/'index.json',ix)
if __name__=='__main__':main()
