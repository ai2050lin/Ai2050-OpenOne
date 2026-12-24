"""Complete position fields for implicit color. P4595 dev endpoint reuse."""
from p4595_score import *
D95=D
D=P/'p4596'
PRE95='20435ea39b3673482e68d118279b4bc8f6663974778a7688cefce2d8c2a6a89e'
stages=(8,14,20,26,32)
def guard96():
    check_write(D,14*2**30);guard95();check(D95/'final.json',PRE95)
    for k,h in jsonread(D95/'final.json')['files'].items():check(ROOT/k,h)
def panel96(part):
    rr,cc=read95(part)
    rr=rr[:len(rr)//2];cc=cc[:len(cc)//2]
    need(all(r['frame']==0 for r in rr) and max(max(c['a'],c['b'])for c in cc)<len(rr),'order')
    if part=='test':
        tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
        for r in rr:
            r['text']=r['text'].replace('Typical blossom color','Usual blossom shade')
            ids=tk.encode(r['text']).ids
            need(r['ids'][:-7]==ids[:-7] and len(ids)==r['end']+7,'suffix')
            r['ids']=ids
    for c in cc:
        u,v=rr[c['a']],rr[c['b']]
        need(u['end']==v['end'] and u['ids'][:5]==v['ids'][:5] and u['ids'][-7:]==v['ids'][-7:] and u['family']==v['family'],'alignment')
    return rr,cc
def labels(y):
    z=center(y[:,:4]);return np.stack([z.mean(1),(z[:,0]-z[:,1]+z[:,2]-z[:,3])/4],1)
class Model96(Run):
    def __init__(self,p,d,part):
        _,old,self.log=b.entry(d)
        rr,self.cc=panel96(part);self.rows=rr
        W=self.W=max(len(r['ids']) for r in rr)
        ten=lambda z:t.tensor(z,device='cuda')
        self.end=ten([r['end']for r in rr]);self.I=t.arange(len(rr),device='cuda')
        self.pos=t.arange(W,device='cuda')[None]
        self.name=(self.pos>=5)&(self.pos<self.end[:,None])
        self.at=self.end[:,None]+t.arange(7,device='cuda')
        self.valid=self.name|((self.pos>=self.end[:,None])&(self.pos<self.end[:,None]+7))
        self.role=t.where(self.name,self.pos-5,self.pos-self.end[:,None]+11).clamp(0,17)
        self.net=net=old.Stream(p['snapshot']);net.net.requires_grad_(False)
        net.net.model.norm.float();self.hues=p['choices']
        self.colors=net.net.lm_head.weight[ten(sum(self.hues,[]))].float().contiguous()
        net.net.lm_head.to_empty(device='meta')
        if part=='dev':
            lex=np.load(D95/'dev1/local/embed.npz')
            need(np.array_equal(cpu(net.net.model.embed_tokens(ten(lex['ids'])).float()),lex['E']),'embeddings')
            ids=panel96('test')[0][0]['ids'][-7:]
            np.savez(d/'question.npz',ids=ids,E=cpu(net.net.model.embed_tokens(ten(ids)).float()))
        self.x=net.net.model.embed_tokens(ten([r['ids']+[0]*(W-len(r['ids']))for r in rr])).float()
        net.net.model.embed_tokens.to_empty(device='meta')
        self.angle=net.rope(self.x[:1],self.pos)
        np.savez(d/'pos.npz',row=cpu(t.where(self.valid)[0]),role=cpu(self.role[self.valid]),length=cpu(self.end-5))
        save(d/'rows.json',dict(rows=rr,cases=self.cc))
    def capture(self,x,d,l):
        np.save(d/f'h{l}.npy',cpu(x[self.valid]))
    def step(self,L,x):
        for h in x.split(32):
            q,k,v=self.qkv(L,h,self.angle)
            z=F.scaled_dot_product_attention(q,k.repeat_interleave(5,1),v.repeat_interleave(5,1),is_causal=True)
            y=h+L.self_attn.o_proj(z.transpose(1,2).reshape_as(h))
            h.copy_(y+L.mlp(L.post_attention_layernorm(y)))
@t.inference_mode()
def development(p,d):
    r=Model96(p,d,'dev');x=r.x
    prev=np.load(D95/'dev1/local/trace.npz')
    errors={}
    for l in range(40):
        if l in stages:
            r.capture(x,d,l)
            if l!=14:
                for k,h in [('m',x[r.I,r.end-1]),('q',x[r.I[:,None],r.at])]:
                    nm=f'{k}{l}';errors[nm]=float(abs(cpu(r.scores(h))-prev[nm][:len(x)]).max())
        with r.net.block(l)as L:r.step(L.float().requires_grad_(False),x)
        r.log('dev B'+str(l),l+1,41)
    errors['full']=float(abs(cpu(r.scores(r.lens(x,r.I)))-prev['full'][:len(x)]).max())
    print(errors,flush=True)
    need(max(errors.values())<.0005,'replay')
    save(d/'replay.json',errors);r.log('done',41,41)
def valid96(tag):
    root=D/tag;dr=root/'local';p=jsonread(root/'offline_plan.json');j=jsonread(dr/'index.json')
    need(p['phase']==4596 and p['parent']==PRE95 and p['offline'] and j['state']=='completed'and p['snapshot']==ix['snapshot'],'stage')
    check(root/'offline_plan.json',j['plan'])
    for k,v in p['code'].items():check(Path(__file__).with_name(k),v)
    for k,v in p['design']['docs'].items():check(D/k,v)
    for k,v in j['files'].items():check(dr/k,v)
    return dr
def stage96(tag,fn):
    guard96();p=initial82(tag)
    need(p['snapshot']==ix['snapshot'] and p['choices']==ix['choices'],'snapshot')
    docs=['protocol.md']
    if tag.startswith('test'):
        seal=jsonread(D/'seal.json')
        for k,v in seal['inputs'].items():check(ROOT/k,v)
        docs+=['formula.md','seal.json','pred.npz']
    p.update(phase=4596,parent=PRE95,seed=4561)
    p['design']=dict(docs={k:sha(D/k)for k in docs},offline=True,precision='FP32',cuts=stages)
    for u in ['p4593_base','p4593_gpu','p4595_panel','p4595_gpu','p4595_generate','p4595_score','p4596_field']+(['p4596_cut']if tag.startswith('test')else []):
        p['code'][u+'.py']=sha(Path(__file__).with_name(u+'.py'))
    p['environment'].update(remainingMiB=4096)
    b.gpu.__globals__['D']=D;b.gpu(p,fn)
if __name__=='__main__':stage96(sys.argv[-1],development)
