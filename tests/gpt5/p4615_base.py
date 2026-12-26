from p4612_bank import *
import p4612_base as engine
T=P/'p4615'
def seal15():
    check_write(T,12<<30)
    assert not (T/'seal.json').exists()
    doc={}
    for root,h in [(R,'bc40ba4482b3b88a9e95b6be87cf3adaf44210a5b874b5bf1bb4a5108fa58717'),(B,'746e7c40c37788895fa0dd1d0de00fe4e697ea84c15bb6ddec97a0c5506a26e3')]:
        assert sha(root/'final.json')==h
        doc[str((root/'final.json').relative_to(ROOT))]=h
    for k,h in read(B/'seal.json').items():
        if 'Qwen3-14B' in k:
            assert sha(ROOT/k)==h
            doc[k]=h
            print(time.strftime('%T'),k,flush=True)
    files=[R/(tag+'.json')for tag in ['qwen','glm']]+[R/i/f for i in ['qg2','gg1','ga1','qa1']for f in (['predict.npz','base.npy'] if i[1]=='g' and i[0]=='q' or i=='gg1' else ['edit.npz','inputs.json'])]
    files+=[B/'test1'/k for k in ['h7.npy','obs.npz','rows.json']]
    assert len(doc)>12
    src={k.replace('\\','/'):v for o in [R,B]for k,v in read(o/'final.json')['files'].items()}
    for f in files:
        k=f.relative_to(ROOT).as_posix()
        doc[k]=sha(f)
        assert doc[k]==src[k],k
    for f in [T/'protocol.md',Path(__file__),*[Path(__file__).with_name(k+'.py')for k in ['p4609_stream','p4609_panel','p4612_base','p4612_bank']]]:
        doc[str(f.relative_to(ROOT))]=sha(f)
    write(T/'seal.json',doc)
def launch(fn):
    def wrapped():
        meta=read(s.out/'plan.json')
        meta['code'].update({p.name:sha(p)for p in Path(__file__).parent.glob('p4615_*.py')})
        write(s.out/'plan.json',meta)
        rr=read(B/'test1/rows.json');assert rr==panel(s.doc,range(32),True)
        x,last,loc=get_x(rr);del x
        s.init_scores()
        h=t.from_numpy(np.load(B/'test1/h7.npy')).cuda()
        fn(rr,last,loc,h)
    engine.B=T
    engine.start(wrapped)
def component(q,k,v,loc,kw):
    assert kw['is_causal'] and kw['attn_mask'] is None
    def dup(z):return z.repeat_interleave(q.size(1)//z.size(1),1)
    z=(q@dup(k).transpose(-1,-2))*kw['scale']
    p=z.masked_fill(t.ones(s.W,s.W,device='cuda',dtype=t.bool).triu(1),-t.inf).softmax(-1)
    return (p*(loc[:,None,None,:]==1))@dup(v)
if __name__=='__main__':seal15()
