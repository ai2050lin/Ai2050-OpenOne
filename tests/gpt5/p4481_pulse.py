"""Native row perturbations. For each dose route the changed prefixes only along the prespecified endpoints."""
import p4481_predict as jvp
from p4481_predict import (src0,tan,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,LAST,BASE,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for,DOSES,LABEL)
ROOT=BASE/'pulse';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='74979fba69c694aa6779d9bf8955bcaed7c13c9ad1359402f0f179e0197b3c0f'
MODE=LABEL+['restore','rollZ']
ARM=['base','self','sham']+[str(d)+'/'+k for d in DOSES for k in MODE]
L=len(ARM)
def arm(d,key='full'):return ARM.index(str(d)+'/'+key)
RULE=('Baseline and self exact hs0-40, native whole pulse exact on separate terminal path, first 15 scores exact. '
 'Small roll input RMS ratio in [.95,1.05], z rescue vs rolled actual write RMS ratio same. Compare projected '
 'movement toward paired natural score change and against sham; require >=.05 difference and lower>0 for directional '
 'preference. Full pulse external 340-name supplied dictionary B34 x diagnostic; name losses, neighbor wins. '
 'Compare effect removing both endpoints (full-bypass projection vs full) and 9998 z recovery vs rolled; each '
 'requires >=.05, lower>0. Separate sufficiency projection when only both endpoints carried. Report strict-first '
 'loss, gains, no labels used to choose arm. All arms simultaneous across A and B; not additive. ')
def design():
    return plan_for(__file__,'pulse','P4481 输入扰动实测及双头物名键、值、绕行和 9998 恢复',
       '双头读入能解释部分单行变化，其他路径也可能独立传递。','固定同色近邻的词元方向，原生全前缀重算，分路交换键和值。',
       RULE+jvp.RULE,dataset(sent),dict(seed=4440,forecast=file_sha(jvp.D/'locked.npz'),parent=REF,arm=ARM),
       ['p4481_source.py','p4481_predict.py'],True,range(41),'Two doses and sham from input. All levels parity. Terminal B28 and B30, normalized B34/9998 and all scores.')
def prior():
    need(file_sha(jvp.D/'index.json')==REF and file_sha(jvp.D/'locked.npz')==read(jvp.D/'conclusion.json')['lock'],'prior')
    jvp.prior();b.prior(jvp)
    for m,k in [(ctl,'X.npy'),(fit,'anchors.json')]:need(file_sha(m.D/k)==read(m.D/'index.json')['files'][k],'dictionary')
def run(q,s):
    t,old,log=base.n.runner(D,3600,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];N=len(rows);save(D/'questions.json',q)
    def pack(y):return t.nn.functional.pad(y.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        keys=jvp.device(t,rows);change=jvp.shift(t,net,keys);spot=keys[-1]
        need(np.array_equal(change.cpu().numpy(),np.load(jvp.D/'locked.npz')['shift']),'input drift')
        local=t.arange(8,device='cuda');reg=t.from_numpy(paths.role(rows)).cuda()
        states=[];meta=[];dose=[];levels=[]
        for i in range(0,N,8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);ix=slice(i,i+8)
            meta.append((mask,rot,pos))
            orig=x[local,spot[ix]].float()
            batch=[x];sizes=[orig.norm(dim=1)]
            for k,d in enumerate([*DOSES,DOSES[0]]):
                delta=change[ix] if k<2 else change[ix].roll(1,-1)
                y=x.clone();y[local,spot[ix]]=(orig+delta*d).to(x.dtype)
                sizes.append((y[local,spot[ix]].float()-orig).norm(dim=1));batch.append(y)
            states.append(batch);dose.append(t.stack(sizes,1))
        np.save(D/'dose.npy',t.cat(dose).cpu().numpy())
        def check(l):
            target=np.load(sent.D/f'main_hs{l:02d}.npy',mmap_mode='r')
            saved=t.cat([v[0][local[:,None],m[2]] for v,m in zip(states,meta)])
            need(np.array_equal(old.bits(saved),target),'natural '+str(l))
            now=[]
            for j,v in enumerate(states):
                ix=slice(8*j,8*j+8);ps=t.stack([spot[ix],meta[j][2][:,0],meta[j][2][:,-1]],1)
                yy=t.stack([x[local[:,None],ps] for x in v],1).float()
                now.append((yy[:,1:]-yy[:,:1]).norm(dim=3))
            levels.append(t.cat(now).cpu().numpy())
        check(0)
        origin=[0]*L;origin[2]=3
        for r,d in enumerate(DOSES,1):
            for key in ['full','restore','rollZ','bypass']:origin[arm(d,key)]=r
        for l in range(40):
            kept={}
            def keep(key,x):kept.setdefault(key,[]).append(x.clone().contiguous())
            if l==28:ends=[t.stack([v[k][:,-1] for k in origin]) for v in states]
            with net.block(l) as layer:
                att=layer.self_attn;mlp=layer.mlp
                for j,(mask,rot,pos) in enumerate(meta):
                    ix=slice(8*j,8*j+8);v=states[j]
                    states[j]=[old.apply(layer,x,mask,rot) for x in v]
                    if l<28:continue
                    Y=ends[j]
                    kvs=[net.qkv(layer,x,rot)[1:] for x in v]
                    last=net.qkv(layer,pack(Y),tuple(z[:,-1:].expand(-1,64,-1) for z in rot))
                    Q,K,V=[z[:,:,:L].permute(2,0,1,3) for z in last]
                    chunks=[]
                    if l in HEAD:
                        h=HEAD[l];sub=slice(128*h,128*(h+1));name=reg[ix]==2;site=(t.arange(64,device='cuda')[None]==spot[ix,None])
                    for beg in range(0,L,8):
                        end=min(L,beg+8);sl=slice(beg,end);size=end-beg
                        def pref(which,y):
                            buf=t.stack([kvs[k][which] for k in origin[sl]])
                            buf[:,:,:,-1]=y[sl]
                            if l in HEAD:
                                suffix='K' if which==0 else 'V'
                                for r,d in enumerate(DOSES,1):
                                    for section,where in [('',name),('site',site)]:
                                        for mode in [suffix,'KV']:
                                            k=arm(d,section+mode)
                                            if beg<=k<end:
                                                target=buf[k-beg,:,h]
                                                target.copy_(t.where(where[:,:,None],kvs[r][which][:,h],target))
                            return buf.flatten(0,1)
                        qx=Q[sl].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        kx=pref(0,K);vx=pref(1,V)
                        o=t.nn.functional.scaled_dot_product_attention(qx,kx,vx,attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        chunks.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del kx,vx,o,qx
                    heads=t.cat(chunks)
                    if l in HEAD:
                        heads[1,:,sub]=heads[0,:,sub]
                        for d in DOSES:
                            heads[arm(d,'head'),:,sub]=heads[arm(d),:,sub]
                            heads[arm(d,'bypass'),:,sub]=heads[0,:,sub]
                        keep('heads',heads[:,:,sub].transpose(0,1))
                    pre=pack(Y)+att.o_proj(pack(heads))
                    mid=layer.post_attention_layernorm(pre)
                    if l==34:
                        G=mlp.gate_proj(mid);U=mlp.up_proj(mid);prod=mlp.act_fn(G)*U
                        keep('x',mid[:,[0,arm(DOSES[0]),arm(DOSES[1]),2]])
                        keep('gate',G[:,:L,9998]);keep('up',U[:,:L,9998])
                        for d in DOSES:
                            for key in ['restore','rollZ']:need(t.equal(mid[:,arm(d)],mid[:,arm(d,key)]),'upstream')
                            prod[:,arm(d,'restore'),9998]=prod[:,0,9998]
                        keep('z',prod[:,:L,9998])
                        M=mlp.down_proj(prod)
                        for r,d in enumerate(DOSES):
                            w=M[:,arm(d,'rollZ')];start=w.float()
                            diff=M[:,arm(d,'restore')].float()-M[:,arm(d)].float()
                            w.copy_((start+diff.roll(1,-1)).to(w.dtype))
                            keep('dose'+str(r),t.stack([diff.norm(dim=1),(w.float()-start).norm(dim=1)],1))
                    else:M=mlp(mid)
                    ends[j]=unpack(pre+M)
                    for k in [0,1,2,arm(DOSES[0]),arm(DOSES[1])]:
                        need(t.equal(ends[j][k],states[j][origin[k]][:,-1]),'native '+str(l)+'/'+str(k))
                if kept:np.savez(D/f'block{l}.npz',**{k:(t.cat(y).cpu().numpy() if k.startswith('dose') else old.bits(t.cat(y))) for k,y in kept.items()})
            check(l+1)
            if l%2==0 or l>=27:log('B'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous();del states,ends
        np.save(D/'level.npy',np.stack(levels,1));np.save(D/'scores.npy',base.util.logits(t,net,out))
        log('done',41,41)
def ratio(a,b,fam):return flow.prev.ratio(a,b,fam)
def proj(x,y,f):return flow.alignment(x,y,f)
def fit0(y,p,f):
    y=y.astype(float).reshape(len(f),-1);p=p.astype(float).reshape(len(f),-1)
    return flow.prev.test_forecast(y,p,np.zeros_like(y),f)['R']
def sizes(v):return np.sqrt(np.mean(v.astype(float)**2,0))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];N=len(rows);fam=np.array([v['family'] for v in rows])
    ref=dict(np.load(jvp.D/'locked.npz'));data=dict(np.load(D/'block34.npz'))
    raw=np.load(D/'scores.npy');dose=np.load(D/'dose.npy')
    need(q==read(D/'questions.json') and np.isfinite(raw).all() and np.isfinite(np.load(D/'level.npy')).all(),'outputs')
    for k in [0,1]:need(np.array_equal(raw[:,k,:15],np.load(sent.D/'main_base.npz')['scores'][:,:15]),'original')
    for k in ['x','up','gate','z']:need(np.array_equal(data[k][:,0],np.load(sent.D/'main_address.npz')[k]),'natural')
    y=center(raw);effect=y-y[:,:1]
    gu=np.stack([f64(data[k]) for k in ['gate','up','z']],2);change=gu-gu[:,:1]
    pick=b.color(raw.reshape(-1,16),q).reshape(N,-1)
    changed=pick!=pick[:,:1];peer=np.arange(N)^2;gap=y[peer,0]-y[:,0]
    correct=np.array([v['strict'] is True for v in read(sent.D/'natural.json') if v['stage']=='main'])
    strict=correct&np.array([u['field']=='flower' for u in rows]);need(strict.sum()==176,'known')
    ids=np.stack([pred.identify(q,f64(data['x'][:,i])) for i in range(4)],1)
    if first:np.save(D/'identity.npy',ids)
    need(np.max(abs(np.load(D/'identity.npy')-ids))<1e-8,'id')
    target=read(fit.D/'anchors.json')['latin'];rival=np.array([target.index(rows[i]['taxon']) for i in peer])
    rms=sizes(dose);scale=(rms[1:]/rms[0]);need(np.max(abs(scale/np.array([*DOSES,DOSES[0]])-1))<.05,'dose check')
    report=dict(scale=scale.tolist(),sham_changed=int(changed[:,2].sum()),sham_lost=int((changed[:,2]&strict).sum()))
    stats=[];heads={}
    for l in HEAD:
        h=f64(np.load(D/f'block{l}.npz')['heads'])
        need(np.array_equal(h[:,0],ref['native'+str(l)]),'head')
        for d in DOSES:
            need(np.array_equal(h[:,arm(d,'head')],h[:,arm(d)]) and np.array_equal(h[:,arm(d,'bypass')],h[:,0]),'isolate')
        heads[l]=h-h[:,:1]
    for i,d in enumerate(DOSES):
        a=arm(d);slot=report[str(d)]={};e=effect[:,a]
        dr=sizes(data['dose'+str(i)]);zscale=float(dr[1]/max(1e-15,dr[0]))
        lose=(ids[:,0,1]>0)&(ids[:,i+1,1]<=0)
        slot['identity']=dict(lost=int(lose.sum()),peer=int((lose&(ids[:,i+1,2]==rival)).sum()),held=int((ids[:,i+1,1]>0).sum()))
        by=slot['predictions']={}
        for l,h in heads.items():by['head'+str(l)]=fit0(h[:,a],ref['head'+str(l)]*d,fam)
        for j,tag in enumerate(MODE):
            k=arm(d,tag);act=effect[:,k]
            if tag in LABEL:
                m=ref['unit'][:,j]*d
                for u,name in enumerate(['g','u','z']):by[tag+name]=fit0(change[:,k,u],m[:,u],fam)
                by[tag]=fit0(act,ref['color'][:,j]*d,fam)
            align=proj(act,e,fam)
            stats.append(dict(dose=d,arm=tag,changed=int(changed[:,k].sum()),lost=int((strict&changed[:,k]).sum()),
                rescued=int((strict&changed[:,a]&~changed[:,k]).sum()),new=int((strict&~changed[:,a]&changed[:,k]).sum()),
                rms=float(np.sqrt(np.mean((act**2).sum(1)))),align=align[0],lo=align[1],hi=align[2],
                color=by.get(tag,[None])[0],z=by.get(tag+'z',[None])[0]))
        slot['forecast']=bool(all(by[k][0]>.10 and by[k][1]>0 for k in ['full','fullz','head28','head30']))
        slot['gap_baseline']=fit0(e,d*gap,fam)
        slot['peer']=proj(e,gap,fam)
        if not i:
            inc=proj(e-effect[:,2],gap,fam);slot['sham']=proj(effect[:,2],gap,fam)
            slot['increment']=inc;slot['directional']=bool(inc[0]>=.05 and inc[1]>0)
        cut=proj(e-effect[:,arm(d,'bypass')],e,fam)
        rescue=proj(effect[:,arm(d,'rollZ')]-effect[:,arm(d,'restore')],e,fam)
        slot['head_removal']=cut;slot['head_pass']=bool(cut[0]>=.05 and cut[1]>0)
        slot['rescue']=rescue;slot['control']=zscale;slot['z_pass']=bool(abs(zscale-1)<.05 and rescue[0]>=.05 and rescue[1]>0)
        slot['lost']=int((strict&changed[:,a]).sum())
    tab=[dict(id=v['case_id'],noun=v['noun'],field=v['field'],strict=bool(strict[i]),choices=pick[i].tolist(),
         z=gu[i,:,2].tolist(),forecast=[float(gu[i,0,2]+d*ref['unit'][i,0,2]) for d in DOSES],identity=ids[i].tolist()) for i,v in enumerate(rows)]
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
