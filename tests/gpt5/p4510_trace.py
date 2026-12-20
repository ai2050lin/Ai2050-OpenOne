"""Complete missing boundaries of the natural signal. Reuse P4508 where available."""
from p4510_field import *
import p4506_value as layout
RT=BASE10/'trace';DT=RT/'local'
PAST=[19,21,22,23,25,27]
def trace_plan(p):
    return dict(phase=4510,scope=SCOPE10,receipt=None,parent=digest(p),probe=file_sha(probe.D/'index.json'),
        script=file_sha(Path(__file__)),reason='Post hoc. Direct species contrast of head effects is almost unrelated across names at B31. Do unperturbed residuals show a shared species contrast earlier? Six observed boundaries insufficient to exclude intermediate alignment.',
        positions='Qwen3-14B, original 1360 rows, no changes. hs[0] embedding through hs[40] pre final RMS. Name mean & last token (deduplicated across parts, causal before part), part token, final token. Check all overlapping P4508 anchor arrays before linking. No replacement of original files.',
        method='Use the P4510 consistency C for paired natural A-B changes across question wording vs common and taxonomic names. Zero-energy contrasts undefined. Secondary B28/H6 and B30/H5 natural. Check strict 4/4 same-species aliases in other-family centered cosine, both frames. No threshold search. Candidate requires Cname>.30 and lower>0 plus strict >=43/85 and >=11/21 stable, in both frames, 3 successive layers. No formal multiplicity or new evidence claim.',
        budget='Storage check 1800MiB for this stage, estimated 1450 MiB; 2700s CUDA. Keep native BF16 for upcoming early selection study.')
def load_trace(l):
    f=np.load(DT/f'hs{l}.npz')
    prev=np.load(probe.D/f'B{l}.npz') if l in PAST else f
    idx=np.arange(N);rep=idx//8*4+idx%4
    return dict(name=prev['name'] if l in PAST else f['name'][rep],last=f['last'][rep],part=prev['part'],end=prev['end'])
def compute_t(q):
    t,old,log=gpu_entry(DT)
    # Raise the local reservation above the old common runner's default.
    runtime=read(DT/'runtime.json');runtime.update(trace_reserve_mib=1800);save(DT/'trace_budget.json',runtime)
    cut,part=layout.layout(q);pos=np.load(probe.D/'positions.npz');mask=pos['name']
    need(np.array_equal(pos['part'],part) and np.array_equal(np.max(np.where(mask,np.arange(64),-1),axis=1),cut-1),'slots')
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,testrows(q))
        weight=t.as_tensor(mask,device='cuda').float()
        weight=weight/weight.sum(1,keepdim=True)
        for l in range(41):
            quota(DT);vals=[]
            for j,s in enumerate(states):
                i=8*j
                vals.append(((weight[i:i+8,:,None]*s.float()).sum(1).to(s.dtype),s[:,int(cut[i])-1],s[:,int(part[i])],s[:,-1]))
            v={k:old.bits(t.cat(a)) for k,a in zip(['name','last','part','end'],zip(*vals))}
            for k in ['name','last']:
                need(np.array_equal(v[k],v[k][np.arange(N)^4]),'visibility '+k)
            if l in PAST:
                ref=np.load(probe.D/f'B{l}.npz')
                for k in ['name','part','end']:
                    need(np.array_equal(v[k],ref[k]),'anchor '+str(l)+k);del v[k]
            if l==0:
                for k in ['part','end']:need(np.array_equal(v[k],v[k][np.arange(N)^2]),'embedding anchor')
            if l==31:need(np.array_equal(v['end'],np.load(D/'step30.npy')[:,1,0]),'B31')
            for k in ['name','last']:
                if k in v:v[k]=v[k][np.arange(N)%8<4]
            np.savez(DT/f'hs{l}.npz',**v)
            del vals,v
            if l<40:
                with net.block(l) as layer:
                    for j,(m,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],m,rot)
            if l%3==0 or l==40:log('hs'+str(l),l+1,41)
def verifyt(p):
    ix=read(DT/'index.json')
    need(ix['state']=='completed' and ix['files']==src.inventory(DT) and ix['plan']==file_sha(RT/'offline_plan.json')==digest(trace_plan(p))
        and len(list(DT.glob('hs*.npz')))==41,'trace')
    return ix
def main():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['local','check']);a=arg.parse_args().action
    p,q=preflight();verify10(p);check07(probe,read(OUT/'complete.json')['stages']['probe']);plan=trace_plan(p)
    if a=='local':
        RT.mkdir(exist_ok=True);b.host.freeze(RT/'offline_plan.json',plan)
        print(parent.now(),'frozen',digest(plan),flush=True)
        with GpuLease():
            DT.mkdir();os.environ.update(AI2050_TEST_WORK_DIR=str(DT))
            ix=dict(start=parent.now(),state='failed',plan=digest(plan))
            try:
                compute_t(q);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=src.inventory(DT),end=parent.now());save(DT/'index.json',ix)
    print(parent.now(),verifyt(p)['state'],file_sha(DT/'index.json'))
if __name__=='__main__':main()
