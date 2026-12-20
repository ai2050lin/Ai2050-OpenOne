"""Local complete readback. Check frozen plan, inventory, BF16 identities and independent directed-pair counts."""
import p4481_source as meta,p4481_predict as j,p4481_pulse as pulse,p4481_share as old,p4481_names as names
import p4481_gallery as gal,p4481_repair as stopped,p4481_exact as share,p4481_trace as trace,p4481_precision as precision
import p4473_verify as audit
from p4481_source import (BASE,LAST,need,read,save,check_write,file_sha,src,HERE,lines,b,np,threadpool_limits,digest,
    dataset,sent,paths,HEAD,f64,HUES,Tokenizer,parent)
def status(mod):
    pf=read(mod.PF);plan=read(mod.ROOT/'plan.json')
    need(pf['plan_sha256']==digest(plan)==digest(mod.design()[0]),'failed plan')
    out=dict(receipt=file_sha(mod.PF),preflight=pf['preflight_id'],plan=pf['plan_sha256'],matches=len(pf['matches']),
       historical=len(pf['historical_matches']),bytes=sum(x.stat().st_size for x in mod.ROOT.rglob('*') if x.is_file()))
    if mod==stopped:
        need(not mod.D.exists() and stopped.REF=='PULSEHASH','stopped')
        out.update(state='stopped_before_compute',index=None)
    else:
        ix=read(mod.D/'index.json')
        need(ix['state']=='failed' and ix['files']==src.inventory(mod.D) and 'duplicate parity' in ix['error'],'original')
        out.update(state='failed',index=file_sha(mod.D/'index.json'),start=ix['start'],end=ix['end'])
    return out
def check_pulse(q):
    rows=q['cases'];sel=meta.select(rows);reg=paths.role(rows)
    ref=np.load(j.D/'locked.npz');x=ref['shift']
    for i,v in enumerate(rows):
        k=sel[i]
        need(v['ids'][k['pos']]==k['row'] and v['ids'].count(k['row'])==1 and k['peer']==sel[i^2]['row'],'source')
        need(np.array_equal(x[i],x[(i+340)%680]),'source direction')
    errors={}
    for l in HEAD:
        hs=f64(np.load(pulse.D/f'block{l}.npz')['heads'])
        a,v,_=paths.source(l)
        error=np.linalg.norm((a[:,:1]@v)[:,0]-hs[:,0])/np.linalg.norm(hs[:,0])
        need(error<.01,'source')
        errors[str(l)]=float(error)
    sample=np.load(pulse.D/'block34.npz')
    g,u,z=[f64(sample[k]) for k in ['gate','up','z']]
    pred=g/(1+np.exp(-g))*u
    for d in j.DOSES:pred[:,pulse.arm(d,'restore')]=pred[:,0]
    errors['product']=float(np.linalg.norm(z-pred)/np.linalg.norm(z));need(errors['product']<.01,'product')
    raw=np.load(pulse.D/'scores.npy');picks=audit.decisions(raw,q)
    need(picks.tolist()==[v['choices'] for v in lines(pulse.D)],'choices')
    score=raw[:,:,:11].astype(float);score-=score.mean(-1,keepdims=True)
    R=lambda first,second:float(1-np.sum((first-second)**2)/np.sum(first**2))
    worst=0.
    for d in j.DOSES:
        report=read(pulse.D/'conclusion.json')[str(d)]['predictions']
        for i,key in enumerate(j.LABEL):
            k=pulse.arm(d,key);r0=R(score[:,k]-score[:,0],d*ref['color'][:,i].astype(float))
            worst=max(worst,abs(r0-report[key][0]))
    need(worst<1e-5,'R')
    return dict(errors=errors,choices=picks.size,max_R_error=worst)
def check_share(q):
    rows=q['cases'];a,y,known,tasks=share.layout(q)
    oldraw=np.load(old.D/'scores.npy');fixed=np.load(share.D/'scores.npy')
    oldz=np.load(old.D/'z.npy');fixedz=np.load(share.D/'z.npy')
    log=read(share.D/'input_audit.json');shift=np.load(share.D/'inputs.npy')
    replay=shift.any(1);replay[:32]=True
    need(log['todo']==np.flatnonzero(replay).tolist(),'replay list')
    need(np.array_equal(oldraw[~replay],fixed[~replay]) and np.array_equal(oldz[~replay],fixedz[~replay]),'reused')
    changed=(fixed[:,:,:15]!=oldraw[:,:,:15]).any(2)|(fixedz!=oldz)
    need(not np.any((shift==0)&changed),'input check')
    oldfail=(np.where(changed[:32])[0]).tolist()
    need(oldfail==[12,13],'failure resolution')
    colors=audit.decisions(fixed,q);oldcolors=audit.decisions(np.load(pulse.D/'scores.npy'),q)
    ref={key:oldcolors[index,[pulse.arm(d) for d in j.DOSES]] for key,index in known.items()}
    ref.update(dict(zip(tasks,colors)))
    seen={};table=lines(share.D);target=meta.select(rows)
    for i,v in enumerate(target[:340]):
        key=v['row'],v['peer']
        members={(key[0],key[1],k) for k,r in enumerate(rows) if key[0] in r['ids']}
        seen[key]=len(members)
        for h in range(2):
            victims=sorted(k for x,c,k in members if rows[k]['taxon']!=rows[i]['taxon'] and ref[x,c,k][h]!=oldcolors[k,0])
            need(victims==table[i+h*340]['victims'],'victims')
    need(sum(seen.values())==len(y),'coverage')
    return dict(keys=len(seen),unique=len(y),repaired=len(log['todo']),changed=log['changed'],affected=changed.sum(0).tolist(),resolved=oldfail)
def gallery():
    q=read(names.D/'roster.json');tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    for v in q['cases']:need(tok.encode(v['text'],add_special_tokens=False).ids==v['ids'],'tokenizer')
    seen=0
    for stage,n in [('pilot',24),('main',208)]:
        for l in range(41):
            st=np.load(gal.D/(stage+f'_hs{l:02d}.npy'),mmap_mode='r')
            need(st.shape==(n,2,5120) and st.dtype==np.uint16,'field');seen+=n*2
    raw=np.vstack([np.load(gal.D/f'{k}_scores.npy') for k in ['pilot','main']])
    choices=audit.decisions(raw[:,None],q)[:,0]
    need(choices.tolist()==[v['choice'] for v in lines(gal.D)],'gallery scores')
    X=f64(np.load(gal.D/'main_hs32.npy')[:,1]);a=np.arange(0,192,3);c=np.r_[a+2,192:208]
    def norm(v):
        y=X[v]-X[v].mean(0);return y/np.linalg.norm(y,axis=1,keepdims=True)
    S=norm(c)@((norm(a)+norm(a+1))*.5).T
    need(abs(S-np.load(gal.D/'similarity.npz')['hs321']).max()<1e-10,'retrieval')
    return dict(positions=seen,primary=int((S[:64].argmax(1)==np.arange(64)).sum()))
def main():
    check_write(BASE,2**20);stats={}
    for mod in [meta,j,pulse,old,names,gal,stopped,share,trace,precision]:
        stats[mod.ROOT.name]=status(mod) if mod in [old,stopped] else audit.stage(mod)
        need(all(x['reasons']==['shared_domain'] for x in read(mod.PF)['matches']),'similar')
        if mod in [old,stopped]:continue
        _,q,s=mod.design()
        rep,tab,summary=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'report '+mod.ROOT.name)
        if summary:src.write_csv(mod.D/'pairs.csv',summary)
    for seq in [['source','predict','pulse','share','gallery','exact','precision'],['source','names','gallery'],['pulse','trace','precision']]:
        for u,v in zip(seq,seq[1:]):need(stats[u]['end']<stats[v]['start'],'order')
    need(file_sha(j.D/'locked.npz')==read(pulse.D/'selection.json')['forecast'] and
         file_sha(names.D/'roster.json')==read(gal.D/'selection.json')['roster'] and file_sha(LAST/'verification.json')==meta.REF,'lock')
    g=np.load(precision.D/'gram.npy');need(np.linalg.eigvalsh(g).min()>-1e-10,'Gram')
    out=dict(stages=stats,code=file_sha(HERE/'p4481_verify.py'),previous=meta.REF,
             bytes=sum(v['bytes'] for v in stats.values()),pulse=check_pulse(q),share=check_share(q),gallery=gallery())
    f=BASE/'verification.json'
    if not f.exists():save(f,out)
    need(out==read(f),'manifest')
    print('verified',file_sha(f))
if __name__=='__main__':main()
