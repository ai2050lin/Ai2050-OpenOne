"""Fixed common-name target, two list forms and independent single-name templates."""
from p4553_base import *
from p4549_native import diagnostics
from p4549_material import choose
LEVELS=[0,1,2,4,8,12,16,20,24,32]
def entry(d):
    import torch as t,psutil,p4440_order as old
    from p4469_cuda import memory
    old.t=t;old.shared=memory;t.manual_seed(4553);t.set_float32_matmul_precision('highest')
    t.backends.cuda.matmul.allow_tf32=False;start=time.monotonic()
    require(psutil.virtual_memory().available>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    def log(label,i,n):
        sec=time.monotonic()-start
        msg=(f'{now()} {label} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={memory()} peak_host_MiB={psutil.Process().memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (d/'output.log').open('a',encoding='utf8') as file:print(msg,file=file,flush=True)
        require(sec<2400 and t.cuda.mem_get_info()[0]>2**30 and psutil.virtual_memory().available>2**30,'resources')
        check_write(d,240*2**20)
    old.log=log;log('start',0,1)
    save(d/'runtime.json',dict(runtime=runtime.runtime_identity(),machine=t.cuda.get_device_name(),plan=sha(d.parent/'offline_plan.json'),
        receipt=None,offline=True,seed=4553,shared='IDXGIAdapter3 non-local',reserve_mib=240))
    return t,old,log


def docs53(roster):
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def ids(x):return tok.encode(x,add_special_tokens=False).ids
    def make0(parts,i,j):
        v=[ids(s)for s in parts];x,b,y,e,z,u,f=np.cumsum(list(map(len,v))).tolist()
        a=ids(''.join(parts));pos=[x,b,y,e,z,u-1,u,f-1]
        require(sum(v,[])==a and f<=64 and z+1<u,'token alignment')
        return dict(i=i,j=j,ids=a,pos=pos)
    alone=[];pairs=[]
    for i,v in enumerate(roster['bank']):
        for k,name in enumerate(v['names']):
            for a,(pre,post)in enumerate([('Target plant\n','\nTypical flower color: "'),('Describe the typical flower color of this plant.\nPlant name\n','\nFlower color: "')]):
                row=make0(['','','','',pre,name,post],i,2*k+a)
                z,u=row['pos'][4:7:2]
                require(row['ids'][z:u]==v['tokens'][k],'span')
                alone.append(row)
    test=[v for v in roster['options']if not v['dev']]
    require(len(test)==609 and not any(v['priorDev']for v in test),'outside selector dev')
    for i,v in enumerate(test):
        n=v['names']
        for j in range(8):
            r=j//4;o=j//2%2;cue=j%2
            row=make0(['Plant list\n',n[o][r],'\n',n[1-o][r],'\nTarget plant\n',n[cue][2],'\nTypical flower color: "'],i,j)
            x,b,y,e,z,w,u,f=row['pos'];a=row['ids']
            require(not set(a[x:b]+a[y:e])&set(a[z:u]),'list vs target')
            pairs.append(row)
        block=pairs[-8:]
        for j,q in enumerate(block):
            z=q['pos'][4];other=block[j^4]
            require(q['ids'][z:]==other['ids'][other['pos'][4]:] and q['pos'][4:]==block[j^2]['pos'][4:],'same cue')
            require(q['ids'][:z]==block[j^1]['ids'][:z],'same list')
    return dict(test=test,alone=alone,pairs=pairs)
def packed(t,net,old,rows):
    extra=(-len(rows))%8
    hs,pos,mask,rot=prep(t,old,net,rows+[rows[-1]]*extra)
    b=[]
    for j,(x,k) in enumerate(zip(hs,pos.split(8))):
        w=max(len(r['ids'])for r in rows[8*j:8*j+8])
        idx=begin(t,x,k)
        b.append([x[:,:w].contiguous(),k,idx])
    return b,mask,rot
def state(t,b,ii):
    return t.cat([x[ii,k[:,-1]]for x,k,_ in b])
def gather(t,b,ii,n,groups):
    # Reduced Gram matrices for every within-genus pair, no held-out state used to choose features.
    means=[];ends=[]
    for x,k,_ in b:
        a=t.arange(x.shape[1],device='cuda')[None,:]
        m=((a>=k[:,4:5])&(a<k[:,6:7])).float()
        means.append((m[:,None,:]@x.float()).squeeze(1)/m.sum(-1,keepdim=True))
        ends.append(x[ii,k[:,5]].float())
    by=[]
    for buf in [means,ends]:
        y=unit(t.cat(buf)[:6*n].cpu().numpy().astype(float)).reshape(n,6,5120)
        grams=[]
        for ix in groups:
            v=y[ix].reshape(-1,5120);grams.append((v@v.T).ravel())
        by.append(np.concatenate(grams))
    return np.stack(by)
def collect(p,d,roster,docs):
    t,old,log=entry(d);heads=p['design']['heads']
    grab={l:([i for i,(b,h,s)in enumerate(heads)if b==l],[h for b,h,s in heads if b==l])for l,h,s in heads}
    save(d/'inputs.json',docs)
    n=len(roster['bank']);g=np.array([x['genus']for x in roster['bank']])
    groups=[np.flatnonzero(g==name) for name in sorted(set(g))]
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        isolated,mask,rot=packed(t,net,old,docs['alone']);batch,mask,rot=packed(t,net,old,docs['pairs'])
        odds=t.full((len(batch),8,16,2),t.nan,device='cuda')
        spectra=[gather(t,isolated,ii,n,groups)]
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,row in enumerate(batch):
                    x=pad(t,row[0])
                    if l in grab:
                        out,a,_,_=diagnostics(t,net,layer,x,mask,rot,row[2])
                        ind,h=grab[l];odds[j,:,ind]=a[:,h,0,:]
                        y=finish(t,layer,x,out)
                        if j==0:require(t.equal(y,old.apply(layer,x,mask,rot)),'attention')
                    else:y=old.apply(layer,x,mask,rot)
                    row[0]=y[:,:row[0].shape[1]].contiguous()
                for row in isolated:
                    y=old.apply(layer,pad(t,row[0]),mask,rot)
                    row[0]=y[:,:row[0].shape[1]].contiguous()
                if l+1 in LEVELS:spectra.append(gather(t,isolated,ii,n,groups))
                log('B'+str(l),l+1,41)
        fields=dict(gram=np.stack(spectra),qk=odds.cpu().numpy())
        for tag,b in [('alone',isolated),('pairs',batch)]:
            end=state(t,b,ii)
            fields[tag]=native_scores(t,net,end[:,None],log)[:len(docs[tag]),0]
            fields[tag+'FP']=np.concatenate([read8(t,net,x).cpu().numpy()for x in end.split(128)])[:len(docs[tag])]
        require(all(np.isfinite(x).all()for x in fields.values())and sum(v.nbytes for v in fields.values())<96*2**20,'size')
        log('saving',41,41);np.savez(d/'field.npz',**fields)
if __name__=='__main__':
    roster=roster53();docs=docs53(roster)
    spec=dict(SPEC53,cuda=True,levels=LEVELS,heads=read(SRC52/'native/offline_plan.json')['design']['heads'],
        single='Two isolated flower frames per scientific, historic, common, independent no-list. Strict within-genus rank1 over all 24 comparisons at both hs12 and 20. Compare input mean, final piece, trigram. Preserve family partitions. Conditional permutation of common within genus and shared across layers and frames. Record all within-genus cosine matrices. Include all same-genus rivals, report same-color separately. No target labels for selection.',
        list='Only eval families. Change two scientific list entries to historical, always target a common name. Two orders, two targets. Signed D at cue end for frozen heads vs controls and sign of all four individual slots. Prespecify both-epithets-changed, subset no cross-list trigrams, same-color and equal total list length. Require D sign bootstrap lower>.50, gain over controls in both lists and same color, report correct answers separately. No blindness claim. Descriptive 4000 family intervals, equal genus.')
    gpu(protocol('natural',spec,['natural'],['material']),collect,roster,docs)
