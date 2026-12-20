"""Independent direct full-sequence replay and one actual following token. No packed terminal shortcut."""
import p4524_base
import p4530_base as core
from p4540_check import *
import traceback,re
def choose(p):
    named=[]
    for i in range(12):
        for arm in ARMS:
            if arm in ('H_wrong','rollH','rollZ'):continue
            if arm in ('F_far','H_far')and p['donors'][i][4]<0:continue
            if arm in ('F_other','H_other')and p['donors'][i][3]<0:continue
            named.append([i,arm])
    eligible=[i for i,x in enumerate(p['items'])if x['primary']and p['donors'][i][2]>=0 and i>=12]
    for k in np.linspace(0,len(eligible)-1,32,dtype=int):
        for arm in ['F','H','H_self','H_alt','H_peer','F_alt','F_peer','N9998']:
            named.append([eligible[k],arm])
    return named
def replay(base,X,d,sample):
    t,old,log=core.gpu_entry(d,seconds=1500)
    with t.inference_mode():
        net=old.Stream(base['snapshot']);net.hues=base['choices']
        q=read(source(4531,'material','questions.json'))
        tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
        n=len(sample);pad=sample+sample[:(-n)%8];count=len(pad)
        codes=[a for i,a in pad];arms=[ARMS.index(a)for a in codes]
        I=np.array([i for i,a in pad]);V=X['V'][I,arms]
        f=X['detail'];raw=np.load(X['d']/'h40.npy',mmap_mode='r')
        rows=[]
        for i,tid in zip(I,V[:,11].astype(int)):
            r=q[base['items'][i]['qid']];s=r['ids']+[int(tid)];require(len(s)<=64,'length')
            rows.append(dict(r,ids=s+[int(net.cfg.pad_token_id or 0)]*(64-len(s))))
        hs=[];pp=[];ii=t.arange(8,device='cuda')
        for i in range(0,count,8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);hs.append(x);pp.append(pos[:,-1])
        for l in range(40):
            check_write(d,1*2**30)
            with net.block(l)as layer:
                hk=None
                if l in (28,30,31,32,33,34):
                    ishead=l in (28,30)
                    module=layer.self_attn.o_proj if ishead else layer.mlp.down_proj
                    vals=f['clean'+str(l)].view(np.uint16)
                    src=t.from_numpy(vals[I].copy()).cuda().view(t.bfloat16)
                    # Explicitly define intervention rules by receiver and fixed donor class.
                    idx=controls()[l] if l<34 else None
                    def intervene(module,args):
                        fixed=args[0].clone()
                        for h,a in enumerate(codes[j:j+8]):
                            row=fixed[h,pp[j//8][h]]
                            if ishead:
                                if a in ('H','H'+str(l)) or a.startswith('H_'):
                                    k={28:6,30:5}[l];row[k*128:(k+1)*128]=0
                                if a=='randH':row[idx*128:(idx+1)*128]=0
                                if a=='reinsert':
                                    k=HEAD[l];row[k*128:(k+1)*128]=src[j+h]
                            elif l==34:
                                if a=='N9998':row[9998]=0
                                if a in ('H_N','reinsert'):row[9998]=src[j+h]
                            else:
                                k={31:13774,32:12687,33:16918}[l]
                                if a in ('Z','Z'+str(l)):row[k]=0
                                if a=='randZ':row[idx]=0
                                if a in ('H_z'+str(l),'reinsert'):row[k]=src[j+h,0]
                                if a=='H_random':row[idx]=src[j+h,6]
                                if '_'in a and a.split('_',1)[1] in DKEY:
                                    col=DKEY.index(a.split('_',1)[1])
                                    # Look up the clean donor independently via its own row, not the packed intervention tensor.
                                    who=base['donors'][int(I[j+h])][col]
                                    require(who>=0,'missing')
                                    row[k]=natural[who,0]
                        return (fixed,)
                    if l in Z:natural=t.from_numpy(vals.copy()).cuda().view(t.bfloat16)
                    hk=module.register_forward_pre_hook(intervene)
                try:
                    for j in range(0,count,8):hs[j//8]=old.apply(layer,hs[j//8],mask,rot)
                finally:
                    if hk is not None:hk.remove()
            if l%5==0 or l>=28:log('B'+str(l),l+1,41)
        x=t.cat([h[ii,k]for h,k in zip(hs,pp)])
        before=old.bits(x)
        require(np.array_equal(before,raw[I,arms]),'literal causal recomputation')
        y=t.cat([h[ii,k+1]for h,k in zip(hs,pp)])
        def top2(raw):
            both=[]
            for a in raw.split(64):
                col=net.logits(t.nn.functional.pad(a,(0,0,0,64-len(a))))[:len(a)].float()
                v,k=col.topk(2,1);both.append(t.cat([k.float(),v],1).cpu().numpy())
            return np.concatenate(both)
        t1=top2(x);t2=top2(y)
        require(np.array_equal(t1[:,2:],V[:,13:15])and np.array_equal(t1[:,0][t1[:,2]>t1[:,3]],V[:,11][t1[:,2]>t1[:,3]]),'token')
        np.savez(d/'continuation.npz',original=before[:n],after=old.bits(y)[:n],first=t1[:n],second=t2[:n])
        records=[]
        for j,(i,a)in enumerate(sample):
            w=tok.decode([int(V[j,11])]);tail=tok.decode([int(t2[j,0])])
            term=bool(tail and (tail[0].isspace() or tail[0]in '".,;:!?')) or tail.startswith('<|')
            unique=V[j,13]>V[j,14] and t2[j,2]>t2[j,3]
            records.append(dict(row=i,qid=base['items'][i]['qid'],arm=a,first=w,next=tail,unique=bool(unique),boundary=term,
                confirmed=w.strip().lower() if unique and term else ''))
        tables(d/'tokens.csv',records);log('done',41,41)
        return dict(replay=len(sample),jasmine=sum(i<12 for i,a in sample),bitwise=True,
             limit='The intervened question is rerun. Append the selected first token and check its next greedy token for a word boundary. Unresolved ties and unfinished responses excluded, no forced full sentences.')
def main():
    root=R/sys.argv[1];d=root/'local';check_write(root,2*2**30)
    X=getdata('eval');p=X['p'];s=choose(p)
    require(not root.exists(),'new location')
    d.mkdir(parents=True)
    plan=dict(provenance=p['provenance'],sample=s,code=sha(Path(__file__)),parent=sha(X['d']/'index.json'),
        goal='Technical verification only: all 12 Jasmine questions in available non-rotated conditions, plus fixed evenly spaced 32 mutual-pair main controls. No new population inference. Confirm scores by full-sequence native interventions and word boundary via next actual token.')
    save(root/'offline_plan.json',plan)
    ix=dict(plan=sha(root/'offline_plan.json'),provenance=p['provenance'],start=now())
    try:
        with core.GpuLease(),threadpool_limits(limits=3):
            os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
            v=replay(p,X,d,s);save(d/'conclusion.json',v)
        ix['state']='completed'
    except BaseException:
        ix.update(state='failed',error=traceback.format_exc());raise
    finally:
        ix.update(end=now(),files={v.name:sha(v)for v in d.iterdir() if v.name!='index.json'})
        save(d/'index.json',ix)
if __name__=='__main__':main()
