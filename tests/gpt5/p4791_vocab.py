"""Reconstruct the entire first-step vocabulary from final normalized states. Use one checkpoint only."""
from p4791_check import *
import torch as t
from p4609_stream import safe_open,GpuLease
from p4469_cuda import memory
def center(a):return a-a.mean(-1,keepdim=True)
def cos(a,b):return t.nn.functional.cosine_similarity(center(a),center(b),dim=-1)
def draw(v,path,w):
    with safe_open(path/w['lm_head.weight'],framework='pt',device='cpu')as h:
        head=h.get_tensor('lm_head.weight').cuda().float()
    assert head.shape==(151552,4096)
    static=t.tensor(np.load(R/'discovery/glm/native.npz')['static']).cuda()
    with safe_open(path/w['model.norm.weight'],framework='pt',device='cpu')as h:
        gamma=h.get_tensor('model.norm.weight').cuda().float()
    direct=head@(gamma[:,None]*t.tensor(col(36,[1925,7888]),device='cuda',dtype=t.float32))
    assert abs(direct-static).max().item()<.0001
    tok=lambda i:tk.decode([int(i)],skip_special_tokens=False)
    ix=t.cat([static[:,0].topk(60).indices,(-static[:,0]).topk(60).indices]).tolist()
    save(atlas/'static.csv',[dict(token=k,text=tok(k),score=float(static[k,0])) for k in ix])
    for root in (R,U):
        tr=np.load(root/'glm/trace.npz');out=lines(root);last=t.tensor(tr['last'],device='cuda')
        rms=t.tensor(tr['denominator'],device='cuda')[::7,None]
        terms=[];worst=0;tot=[];tops=[];start=time.time()
        for n in range(0,len(out)//7,32):
            stop=min(len(out)//7,n+32);m=stop-n;seq=out[n*7:stop*7];log=(last[n*7:stop*7]@head.T).reshape(m,7,-1)
            scores,idx=log.topk(2)
            worst=max(worst,float((scores[:,:,0]-t.tensor([x['logit']for x in seq],device='cuda').view(m,7)).abs().max()))
            assert idx[:,:,0].flatten().tolist()==[x['first']for x in seq]
            if root==U:continue
            a,b,c,d,e,g,h=log.unbind(1);z=t.tensor([x['z']for x in seq[::7]],device='cuda',dtype=t.float32)[:,None]
            pred=z*static[:,0]/rms[n:stop];real=a-b;pulse=(g-h)/4
            baseline=t.tensor([x['delta']for x in seq[2::7]],device='cuda')[:,None]
            controlz=t.tensor(tr['z0'][2,n:stop,list(tr['keep']).index(7888)],device='cuda')[:,None]
            ctrl=t.sign(controlz)*baseline/t.linalg.vector_norm(t.tensor(col(36,[7888]),device='cuda',dtype=t.float32))*static[:,1]/rms[n:stop]
            winner=idx[:,0,0:1];second=idx[:,0,1:2]
            def margin(x):return (x.gather(1,winner)-x.gather(1,second))[:,0]
            # Crosscheck max against competitors under the fixed downstream model, using the true unmodified starting logits.
            predWin=(a-pred).argmax(-1);eff=margin(real);fix=margin(pred)
            kl=(a.softmax(1)*(a.log_softmax(1)-b.log_softmax(1))).sum(1)
            trial=t.stack([cos(real,pred),cos(pulse,static[:,0]),cos(a-c,ctrl),cos(real,static[:,1]*z),cos(pulse,static[:,1]),
                eff,fix,margin(a),margin(b),kl,center(real).norm(dim=1),center(pred).norm(dim=1),margin(pulse)],1).cpu().numpy()
            loc=pulse.topk(10).indices.cpu().tolist();neg=(-pulse).topk(10).indices.cpu().tolist()
            tops.append(center(pulse).cpu().numpy())
            for j,x in enumerate(seq[::7]):
                k=dict(item=x['item'],row=x['row'],name=x['name'],form=x['form'],group=x['group'],split=x['split'],z=x['z'],actual=x['first'],off=seq[j*7+1]['first'],pred=int(predWin[j]),positive=loc[j],negative=neg[j])
                k.update(dict(zip('cos pulseCos ctrlCos wrongCos wrongPulse topEffect staticEffect rawMargin offMargin kl actualNorm predictedNorm pulseMargin'.split(),map(float,trial[j]))))
                terms.append(k)
            if n%128==0:print(time.strftime('%T'),n+m,'/483',round(time.time()-start,1),'s',t.cuda.max_memory_allocated()//2**20,memory(),flush=True)
        assert worst<.01
        if root==R:
            write(R/'vocab.json',terms);save(atlas/'vocab.csv',terms)
            pulse=np.concatenate(tops)
            for form in range(4):
                ids=[x['item']for x in terms if x['form']==form and x['split']=='test']
                mean=pulse[ids].mean(0);order=np.argsort(mean)
                for k in [*order[-20:][::-1],*order[:20]]:
                    tot.append(dict(form=form,token=int(k),text=tok(k),mean=float(mean[k]),n=len(ids),sd=float(pulse[ids,k].std())))
            save(atlas/'pulse.csv',tot)
        write(root/'vocabcheck.json',dict(error=worst,vocab=len(head),n=len(out),time=time.strftime('%F %T'),gpu=t.cuda.get_device_name(),peakMiB=t.cuda.max_memory_allocated()//2**20))
        print(root,worst,flush=True)
if __name__=='__main__':
    check_write(R,5<<30);atlas.mkdir(parents=True,exist_ok=True)
    with GpuLease(),t.no_grad():
        t.set_float32_matmul_precision('highest')
        path=MODELS['glm'];draw('glm',path,read(path/'model.safetensors.index.json')['weight_map'])
