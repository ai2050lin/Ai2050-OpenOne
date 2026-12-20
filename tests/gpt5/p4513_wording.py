"""One new wording, unchanged species. Behavior first. No new model or center access."""
from p4513_attention import *
import p4487_common as grid
import re
FR13=BASE13/'wording';FD13=FR13/'local'
COUNT=680
GRAM=['In a botanical description of\n','\nwhat color would normally be listed for its\n','\n? Answer with a single English color word.\nThe color is "']
def material(q):
    tok=grid.Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    old=q['cases'][:64]+q['cases'][376:1056]
    out=[]
    for i,v in enumerate(old):
        name=v['noun'];field=v['field'];text=GRAM[0]+name+GRAM[1]+field+GRAM[2]
        e=tok.encode(text,add_special_tokens=False)
        def span(start,s):
            a=[k for k,(b0,end) in enumerate(e.offsets) if end>start and b0<start+len(s)]
            need(tok.decode([e.ids[x] for x in a]).strip()==s,'span')
            return a
        n=span(len(GRAM[0]),name);p=span(len(GRAM[0]+name+GRAM[1]),field)
        need(len(p)==1 and n[-1]<p[0] and len(e.ids)<=64 and tok.decode(e.ids)==text and
            not set(re.findall('[a-z]+',text.lower()))&set(grid.HUES),'alignment')
        out.append(dict(v,stage='pilot' if i<64 else 'wording',case_id='botany.'+v['case_id'],text=text,ids=e.ids,
               spans=dict(N=n,P=p),pos=[n[-1],p[0],p[0]+1,len(e.ids)-1]))
    need(len(out)==744 and len({v['text'] for v in out})==744 and not {v['text'] for v in out}&{v['text'] for v in q['cases']},'wording')
    need(not {v['family'] for v in out[:64]}&{v['family'] for v in out[64:]},'pilot')
    for i,x in enumerate(out):
        p=x['pos'][1];a=x['ids'];c=out[i^4]['ids'];z=out[i-i%8]
        need(len(a)==len(c) and [j for j in range(len(a)) if a[j]!=c[j]]==[p] and
           len(a)-p==len(z['ids'])-z['pos'][1] and a[-1]==z['ids'][-1],'pair')
    return out
def design13(q,rows):
    return dict(scope=SCOPE13,receipt=None,phase=4513,snapshot=q['snapshot'],source=REF13,code=file_sha(Path(__file__)),
       common=digest(plan13(q)),grammar=GRAM,rows=digest(rows),arms=ARM,
       criteria='One held wording on same species as original. No claim of unseen plants. Pilot 64 disjoint-family items then 680 test. P4487 full-vocabulary color gate >=65% overall and >=55% per part/name cell before using interventions. No tuning; if failed stop. Attain same decisions as attention plan in all 8 panels per endpoint. Keep prior card rank. Main T for alias and conditional K increment. No cross-frame donor. Report matched E25/E27 endpoint changes separately. Precision sensitivity. Contrast novelty only on this exact wording.',
       collection='For main hold all 41 natural hs positions last name, part token and final. Save B28 and 30 natural head vectors. Causal pairs single token. Identical path code and anchors before switching. Local D estimate 930 MiB. CUDA 2700s serial.')
def natural(t,old,net,q,rows,log):
    d=FD13;ii=t.arange(8,device='cuda')
    for name,items,offset in [('pilot',rows[:64],0),('new',rows[64:],40)]:
        states=[];meta=[];poses=[];main=name=='new'
        for j in range(0,len(items),8):
            x,m,r,pos=old.inputs(net,items[j:j+8]);states.append(x);meta.append((m,r));poses.append(pos[:,[0,1,3]])
        def capture(l):
            z=t.cat([v[ii[:,None],p] for v,p in zip(states,poses)])
            np.save(d/f'hs{l}.npy',old.bits(z))
        for l in range(40):
            quota(d)
            if main:capture(l)
            if main and l==25:start=states.copy()
            with net.block(l) as layer:
                bank=[]
                def hook(m,inputs):
                    i=128*HEAD[l];bank.append(inputs[0][:,-1,i:i+128].clone())
                a=layer.self_attn.o_proj.register_forward_pre_hook(hook) if main and l in HEAD else None
                try:
                    for j,(mask,rot) in enumerate(meta):states[j]=old.apply(layer,states[j],mask,rot)
                finally:
                    if a is not None:a.remove()
                if bank:np.save(d/f'head{l}.npy',old.bits(t.cat(bank)))
            if l%4==3:log(name+str(l),offset+l+1,96)
        if main:capture(40)
        y=tr.live.base.util.logits(t,net,t.cat([x[:,-1:] for x in states]))[:,0]
        np.save(d/(name+'.npy'),y);g=grid.gate(y,q);save(d/(name+'.json'),g)
        print(parent.now(),name,g,flush=True)
        need(g['passed'],'behavior '+name)
        if main:return start,meta
def finish_new(d,t,net,ns,ys):
    a=[];z=[]
    for x in ns:a.append(tr.live.base.util.logits(t,net,t.cat(x).cuda().contiguous()))
    ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
    weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
    for x in ys:
        logits=norm(x.cuda())@weights.T
        z.append(t.stack([r.logsumexp(-1) for r in logits.split(sizes,-1)],-1).cpu().numpy())
    np.savez(d/'scores.npz',native=np.stack(a,axis=1).reshape(COUNT,32,4,-1),tail32=np.stack(z,axis=1).reshape(COUNT,32,4,-1))
def gather(t,li):return np.stack([t.cat(v).cpu().numpy() for v in li],axis=1).reshape(COUNT,32,4,-1)
def run_new(q,rows):
    d=FD13;t,old,log=gpu_entry(d)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states,meta=natural(t,old,net,q,rows,log)
        ids=t.as_tensor(np.arange(COUNT)[:,None]^[0,2,4,6],device='cuda')
        np.save(d/'donors.npy',t.stack([ids,ids^1],dim=1).cpu().numpy())
        heads={l:np.load(JD/f'b{l}.npz')['heads'] for l in [25,26]}
        peer=t.arange(8,device='cuda')^4
        part=[v['pos'][1]+64-len(v['ids']) for v in rows[64:]]
        for l in range(25,40):
            quota(d);cache=[];donor=None;na=[[] for _ in range(4)];fp=[[] for _ in na];bank=[]
            if l==25:ends=[s[:,-1:].repeat(1,32,1) for s in states]
            if l==28:
                ns=[[v[:,i*8:i*8+8].repeat_interleave(4,dim=1).cpu() for v in ends] for i in range(4)]
                ys=[t.cat(n).float() for n in ns];del ends
            if l in HEAD:
                rawhead=t.from_numpy(np.load(d/f'head{l}.npy')).cuda().view(t.bfloat16)
                donor=[rawhead[ids].repeat(1,8,1)]*3+[rawhead[ids^1].repeat(1,8,1)]
            with net.block(l) as layer:
                att=layer.self_attn
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j];sl=slice(j*8,j*8+8)
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<25:continue
                    _,K,V=net.qkv(layer,raw,rot)
                    if l<=26:
                        ends[j]=callback13(t,old,net,layer,l,ends[j],raw,K,V,mask,rot,int(part[j*8]),peer,states[j],bank,heads[l])
                        continue
                    if l==27:
                        h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,ends[j],rot),K,V)
                        ends[j]=tr.step(t,layer,ends[j],h,l,[]);continue
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous()))
                    for i in range(4):
                        y=ns[i][j].cuda()
                        h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,y,rot),K,V)
                        if donor is not None:
                            if i==0:need(t.equal(h[:,0,128*HEAD[l]:128*(HEAD[l]+1)],rawhead[sl]),'free head')
                            put(h,l,donor[i][sl])
                        x=tr.pack(t,y)+att.o_proj(tr.pack(t,h))
                        val=mlp(t,layer,x,l,na[i])[:,:32].contiguous()
                        if i==0 and l<39:need(t.equal(val[:,0],states[j][:,-1]),'natural')
                        ns[i][j]=val.cpu()
                if bank:
                    np.savez(d/f'b{l}.npz',**{k:np.concatenate([v[k] for v in bank]) for k in ('count32','max32')})
                if l>=28:
                    layer.float()
                    for i in range(4):
                        ys[i]=advance(t,net,layer,ys[i].cuda(),meta,cache,l,None if donor is None else donor[i],fp[i]).cpu()
                        need(t.isfinite(ys[i]).all(),'finite')
                    cache.clear()
                if l==34:np.savez(d/'units.npz',native=gather(t,na),tail32=gather(t,fp))
                if l%4==0 or l>=24:log('B'+str(l),l+56,96)
        del states
        finish_new(d,t,net,ns,ys);log('done',96,96)
def anchors_new(q):
    d=FD13;z=np.load(d/'scores.npz');r={}
    for k in ['native','tail32']:
        a=z[k];r[k]=float(abs(a[:,5,:,:15]-a[:,10,:,:15]).max())
        need(r[k]<(1e-12 if k=='native' else 1e-4) and np.isfinite(a).all(),'joint')
    raw=np.load(d/'new.npy');r['free']=float(abs(z['native'][:,0,0,:15]-raw[:,:15]).max())
    need(r['free']==0 and grid.gate(raw,q)['passed'],'natural')
    for i in range(41):
        v=np.load(d/f'hs{i}.npy');need(v.shape==(680,3,5120) and np.array_equal(v[:,0],v[np.arange(COUNT)^4,0]),'visibility')
    return r
def verify_new(q):
    d=FD13;ix=read(d/'index.json');rows=material(q)
    need(ix['plan']==digest(design13(q,rows))==file_sha(FR13/'offline_plan.json') and
         ix['files']==src.inventory(d) and ix['state']=='completed' and rows==read(d/'questions.json'),'index')
    need(ix['anchors']==anchors_new(q),'raw')
    return ix
def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['plan','local','check']);act=ap.parse_args().action
    q=check13();rows=material(q);p=design13(q,rows)
    if act!='check':
        FR13.mkdir(exist_ok=True);b.host.freeze(FR13/'offline_plan.json',p)
        print(parent.now(),len(rows),max(len(v['ids']) for v in rows),digest(p),flush=True)
    if act=='plan':return
    if act=='local':
        valid13(q);fixture13()
        with GpuLease():
            FD13.mkdir();save(FD13/'questions.json',rows);os.environ.update(AI2050_TEST_WORK_DIR=str(FD13))
            ix=dict(start=parent.now(),state='failed',plan=digest(p))
            try:
                run_new(q,rows);ix['anchors']=anchors_new(q);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=src.inventory(FD13),end=parent.now());save(FD13/'index.json',ix)
    print(parent.now(),verify_new(q)['anchors'],file_sha(FD13/'index.json'))
if __name__=='__main__':main()
