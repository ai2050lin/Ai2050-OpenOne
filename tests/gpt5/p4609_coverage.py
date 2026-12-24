"""Post-calibration extension to the rest of the old Qwen-selected panel."""
import p4609_stream as s
from p4609_stream import t,np,read,write,sha,ROOT,R,P,Tokenizer
@t.no_grad()
def test():
    assert s.tag=='glm'
    raw=P/'p4602/panel.json'
    assert sha(raw)==read(R/'seal.json')[str(raw.relative_to(ROOT))]
    d=read(raw);pick=[0]+[i for i in range(101) if i not in s.doc['ids']]
    assert len(pick)==70
    ii=[0,1,3,4,6,7,9,10]
    tok=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    rows=[tok.encode(d['rows'][i*16+j]['text']).ids for i in pick for j in ii]
    w=max(map(len,rows))
    write(s.out/'material.json',dict(protocol=sha(R/'coverage.md'),pick=pick,ii=ii,rows=rows))
    if w>s.W:
        rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
        s.rot=rope(t.empty(1,w,s.H,device='cuda'),t.arange(w,device='cuda')[None])
    v=s.load('model.embed_tokens.weight',t.tensor([r+[0]*(w-len(r))for r in rows]))
    s.init_scores()
    for j in range(40):
        s.fwd(v,j)
        if j%5==4:s.log('calibrate '+str(j),2*j+11)
    pred=s.score(v,t.tensor(list(map(len,rows)),device='cuda')-1).cpu().numpy().reshape(-1,8,11)
    base=np.load(R/'gg1/base.npy')[:,0][:,ii]
    err=float(abs(pred[0]-base[0]).max());assert err<.001,err
    allp=np.empty((101,8,11),dtype='float32')
    allp[pick[1:]]=pred[1:];allp[s.doc['ids']]=base
    assert np.isfinite(allp).all()
    np.save(s.out/'all.npy',allp)
    y=allp.argmax(-1);g=np.array([p['gold']for p in d['pairs']])[:,None]
    out=dict(err=err)
    for name,sel in [('orig',s.doc['ids']),('extra',pick[1:]),('all',list(range(101)))]:
        ok=y[sel]==g[sel];stable=np.ptp(y[sel],axis=1)==0
        out[name]=dict(n=len(sel),correct=int(ok.sum()),both=int(ok.all(1).sum()),stable=int(stable.sum()),plant=int(ok.reshape(-1,4).all(1).sum()),ids=np.array(sel)[ok.all(1)].tolist())
    write(s.out/'coverage.json',out);print(out)
if __name__=='__main__':s.launch(test)
