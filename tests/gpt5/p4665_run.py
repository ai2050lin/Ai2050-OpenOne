from p4665_plan import *
import sys
import p4612_base as runner
from p4609_stream import t
import p4609_stream as s

@t.no_grad()
def run():
    s.init_scores()
    doc=read(B/(s.tag+'.json'))
    rows=doc['rows'];arms=doc['arms']
    def gpu(x):return t.as_tensor(x,device='cuda')
    x,last=runner.inputs([r['ids']for r in rows])
    name=s.span(rows)
    rec=gpu([a['rec']for a in arms]);donor=gpu([a['donor']for a in arms])
    attr=gpu([r['attr']for r in rows]);adj=gpu([r['adj']for r in rows])
    assert (name[rec]==name[donor]).all() and (last[rec]==last[donor]).all()
    pos=gpu([r['pos']+[0]*(s.W-len(r['pos'])) for r in rows])
    rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
    rot=rope(t.empty(1,s.W,s.H,device='cuda'),pos)
    allidx=t.arange(len(rows),device='cuda')
    def forward(layer,y,idx,grab=False,bank=None):
        buf=[]
        for i,c in enumerate(y.split(48)):
            sl=slice(i*48,(i+1)*48)
            m=idx[sl]
            def hook(mod,args,out):
                if grab:buf.append(out)
                if bank is not None:return t.where(name[m,:,None],bank[donor[sl]],out)
            handle=layer.self_attn.v_proj.register_forward_hook(hook) if grab or bank is not None else None
            try:c.copy_(layer(c,position_embeddings=tuple(r[m]for r in rot),use_cache=False))
            finally:
                if handle:handle.remove()
        if grab:return t.cat(buf)
    for k in range(14):
        if k in [0,4,8]:
            z=t.stack([s.pool(x,name),x[allidx,gpu([r['end']-1 for r in rows])],x[allidx,attr],x[allidx,last]],1)
            np.save(s.out/f'early{k}.npy',z.cpu().numpy())
            del z
        with s.layers(k)as (layer,):
            if k==8:bad=x[rec].clone()
            if 8<=k<=12:
                v=forward(layer,x,allidx,grab=True)
                forward(layer,bad,rec,bank=v)
                del v
            else:
                forward(layer,x,allidx)
                if k==13:forward(layer,bad,rec)
        if k%2==0:s.log('pre B'+str(k),2+k)
    role=t.arange(s.W,device='cuda')[None,:]
    bits=name.long()+2*(role==attr[:,None])+4*(role==last[:,None])
    assert ((bits==2).sum(1)==1).all() and ((bits==4).sum(1)==1).all()
    assert ((bits[allidx,adj])==0).all()
    nr=len(arms)
    y=t.empty((9,nr,s.W,s.H),device='cuda')
    for k in range(9):
        flag=(bits[rec]&k)>0 if k<8 else (role==adj[rec,None])
        y[k]=t.where(flag[:,:,None],x[rec],bad)
    del bad
    inds=rec.repeat(9)
    for k in range(14,40):
        with s.layers(k)as (layer,):
            forward(layer,x,allidx)
            forward(layer,y.flatten(0,1),inds)
        s.log('response B'+str(k),15+int(82*(k-13)/26))
    clean=s.score(x,last).cpu().numpy()
    scores=t.stack([s.score(z,last[rec])for z in y]).cpu().numpy()
    assert np.isfinite(scores).all() and np.isfinite(clean).all()
    np.savez(s.out/'scores.npz',clean=clean,y=scores)
    original=np.load(prev/(s.tag[0]+'s')/'y.npy')
    delta=max(np.max(abs(c-original[r['lang'],int(r['frame']==8),r['obj']])) for r,c in zip(rows,clean)if r['frame']in [0,8])
    selfid=[i for i,a in enumerate(arms)if a['mode']=='self']
    errors=dict(replay=float(delta),self=float(abs(scores[:,selfid]-clean[rec.cpu().numpy()[selfid]]).max()))
    write(s.out/'audit.json',errors)
    print(errors,flush=True)
    assert max(errors.values())<.005
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        check_write(B,12<<30)
        assert not (B/'seal.json').exists()
        files=[prev/'final.json',prev/'words.json',prev/'qs/y.npy',prev/'gs/y.npy',
             B/'panel.json',B/'source.json',B/'qwen.json',B/'glm.json',B/'protocol.md',
             *[code/f for f in ['p4665_plan.py','p4665_run.py','p4612_base.py','p4609_stream.py','p4609_panel.py']]]
        write(B/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:
        for k,h in read(B/'seal.json').items():assert sha(ROOT/k)==h
        runner.B=B
        runner.start(run)
