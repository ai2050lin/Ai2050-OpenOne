"""P4741. Full paired receiver/cache cross, dose grid and branch controls."""
from p4740_run import masked,s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,save,features,full,F,readrows,capture,seal,products
from p4741_panel import *
def forecast(tag,fs):
    d=old40/tag
    e=np.load(d/'rows_early.npz');m=np.load(d/'rows_map.npz')
    L=dict(zip(read(d/'rows_arms.json'),center(np.load(d/'scores.npz')['logits'].astype(float))))
    h=float(m['half']);z=m['z'].astype(float)
    S=(L['plus']-L['minus'])/(2*h)
    Y=np.c_[L['D'],S,z[2]-z[1]].reshape(384,4,2,-1).mean(1)
    out={'train':Y,'cap':np.quantile(abs(Y[:,:,22]),.95)}
    for k,v in fs.items():
        X=e['hs'+str(k)].astype(float).reshape(3,384,4,2,-1).mean(2)
        q=v[:,128:].astype(float)
        out['p'+str(k)]=np.stack([krr(X[:,:,j],Y[:,j],q[:,j::2])for j in (0,1)],1).reshape(-1,23)
        out['hs'+str(k)]=v[:,128:]
    save('early',**out);seal('early')
    return out
def common(v):
    a=v[:64].reshape(16,4,-1).mean(0)
    return a[ar(4)^1]-a
def norm(v):
    return (v.square().mean(-1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
@t.no_grad()
def run(doc):
    end=doc['model']['blocks'];at=end-6;heads=doc['model']['heads']
    prior=np.load(old40/s.tag/'rows_map.npz');idx=gpu(prior['idx']);j=int(prior['j']);chosen=prior['chosen']
    half=float(prior['half']);d=readrows(at,prior['idx'][:3].tolist());chk={}
    rows=doc['cal']+doc['rows'];n=len(rows);fr=gpu([r['frame']for r in rows])
    x,p=runner.inputs([r['ids']for r in rows]);ii=ar(n);fs={};track={}
    assert (p==p[ii^1]).all() and (p[128:]==p[ii[128:]^2]).all()
    span=gpu([[q in r['N']or q in r['R']for q in range(s.W)]for r in rows])
    for k in range(at+1):
        if k in (0,8,14):
            fs[k]=cpu(features(x,p,rows));track['m'+str(k)]=common(x[ii,p])
        if k==14:
            e=forecast(s.tag,fs);fs.clear()
            s.log('predictions sealed',26)
            h=x[ii,p][None].expand(2,-1,-1).clone()
        with s.layers(k)as(b,):
            _,_,mem=capture(b,x,p,k,d,heads)
            if k>=14:
                prev=h
                h,ao,z=masked(b,mem,p,prev,span,int(chosen[k,0]),heads,idx)
                del mem
                if k==at-2:h=t.cat([h,h[:1]])
                if k==at:
                    gu=products(prev,ao,d,j);zz=z[:,:,j]
                    col=b.mlp.down_proj.weight[:,idx[j]]
                    chk['native']=float(abs(h[0]-x[ii,p]).max())
                    chk['product']=float(abs(gu.prod(-1)-zz).max())
                    D=h[2]+(zz[1]-zz[2])[:,None]*col
                    track['mD']=common(D);M=track['mD'][fr];u=half*col
                    save('map',gu=gu,z=zz,pos=p,chosen=chosen,idx=idx,j=j,half=half,col=col,D=D,**track)
                    dose=np.clip(e['p14'][:,22],-e['cap'],e['cap'])
                    q=gpu(np.r_[np.zeros(128),dose]).float()
                    base={'nat':h[0],'NR':h[1],'J':h[2],'true':D+(zz[2]-zz[1])[:,None]*col,'pred':D+q[:,None]*col}
                    for sign in [-1,1]:
                        for size in [2,4,8]:base[str(sign*size)]=D+sign*size*u
                    rand=t.randn_like(D);a=F.normalize(M,dim=1)
                    r=F.normalize(rand-a*(rand*a).sum(1,keepdim=True),dim=1)*M.norm(dim=1,keepdim=True)
                    chk['energy']=float(abs(M.norm(dim=1)-r.norm(dim=1)).max())
                    chk['orth']=float((F.normalize(r,dim=1)*a).sum(1).abs().max())
                    def tri(v):return t.stack([v,v+u,v-u])
                    vec={'D':D,'shared':D+M,'rand':D+r,'back':D-M,'other':D[ii^1]}
                    for name in ['m0','m8','m14']:
                        v=track[name][fr];vec[name]=D+v;vec['rest'+name]=D+(M-v)
                    for name,v in vec.items():
                        for a,b0 in zip(['','+','-'],tri(v)):base[name+a]=b0
                    test=slice(128,None)
                    labels=list(base);y=t.stack(list(base.values()))
                    # Switch complete prefix K,V between objects within equal-length pairs.
                    groups=[tri(v[test])for v in (D,D+M)]
                    arms={k:t.cat(groups)for k in ['kv','att','mlp','rms','both','same']}
                    delta=t.stack([t.zeros_like(u),u,-u])
                    del base,groups,vec,h,prev
        s.log('B'+str(k),int(60*(k+1)/(at+1)))
    assert max(chk.values())<.01,chk
    def read_slope(v):
        ll=last_score(v)
        return t.stack([ll,ll*norm(v)/norm(v[:1])])
    track2=[read_slope(tri(D[test])),read_slope(tri((D+M)[test]))]
    levels=[]
    for k in range(at+1,end):
        with s.layers(k)as(b,):
            _,_,kv=natural(b,x,p,ii>=0,True)
            cut=tuple(v[test]for v in kv)
            for key,v in arms.items():
                for group in v.split(3):
                    if key=='both':
                        step(b,cut,group[:1],p[test])
                        group[1:]=group[:1]+delta[1:,None,:]
                    elif key=='kv':
                        step(b,tuple(a[ar(len(a))^2] for a in cut),group,p[test])
                    else:step(b,cut,group,p[test],'kv' if key=='same' else key)
            for chunk in y.split(5):step(b,kv,chunk,p)
            del kv,cut
            levels.append(t.stack([read_slope(y[labels.index(key):labels.index(key)+3,test])for key in ('D','shared')]))
        s.log('suffix B'+str(k),60+6*(k-at))
    ll=last_score(y)
    chk['natural']=float(abs(ll[0]-last_score(x[ii,p])).max())
    chk['true']=float(abs(ll[2]-ll[3]).max())
    chk['format']=float(abs(ll[labels.index('other')]-ll[labels.index('D'),ii^1]).max())
    chk['same_all']=float(abs(last_score(arms['same'])-ll[labels.index('D'):labels.index('D')+6,test]).max())
    for key,v in arms.items():
        if key!='kv':
            chk[key]=float(abs(last_score(v[::3])-ll[[labels.index('D'),labels.index('shared')],test]).max())
    chk['kvturn']=float(abs(last_score(arms['kv'][:1])-ll[labels.index('D'),test]).max())
    assert chk.pop('kvturn')>0
    assert max(chk.values())<.01,chk
    # Explicit reverse assembly, the other off-diagonal from the same quadruple
    # is available by swapping rows (i xor 2). Both natural cells already exist.
    save('suffix',levels=t.stack([t.stack(track2),*levels]),**{k:t.stack([read_slope(w)for w in v.split(3)])for k,v in arms.items()})
    write(s.out/'arms.json',labels);write(s.out/'audit.json',chk)
    del arms,x,levels
    t.cuda.empty_cache();full(y);s.log('scored',98)
def go(tag):
    check_write(R,8<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir();t.manual_seed(4741);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4741,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            run(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])
