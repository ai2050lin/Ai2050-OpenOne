"""Natural behaviour gate, no learning or answers in prompts."""
from p4610_base import *
@t.no_grad()
def run():
    assert s.tag=='glm'
    old=P/'p4598';p56=P/'p4563';files={}
    for d,f in [('material','bank.json'),('capture','field.npz')]:
        x=p56/d/'local'
        assert sha(x/f)==read(x/'index.json')['files'][f]
        files[str(x/f)]=sha(x/f)
    for f in [old/'panel.json',old/'test1/local/effects.npz']:
        assert sha(f)==read(old/'final.json')['files'][f.relative_to(ROOT).as_posix()]
        files[str(f)]=sha(f)
    for k in [old/'test1',p56/'capture']:
        plan=read(k/'offline_plan.json')
        assert plan['choices']==read(R/'qwen.json')['colors'] and plan['snapshot']['model_snapshot']==read(O/'grad2/offline_plan.json')['snapshot']['model_snapshot']
    tok=Tokenizer.from_file(str(G/'tokenizer.json'));qt=Tokenizer.from_file(str(Q/'tokenizer.json'))
    data=read(old/'panel.json')['rows']
    rows=[];q=[];sc=np.load(old/'test1/local/effects.npz')['nat40']
    for i,r in enumerate(data):
        for j in range(2):
            text=r['texts'][j];assert qt.encode(text).ids==r['inputs'][j]
            rows.append(dict(domain='flower',obj=r['id'],family=r['family'],genus=r['genus'],label=r['name'],form=r['form'],slot=0,template=j,gold=r['gold'],text=text))
            q.append(sc[j,i])
    sc=np.load(p56/'capture/local/field.npz')['score'][:,0,:11]
    for i,r in enumerate(read(p56/'material/local/bank.json')['rows']):
        if r['group']=='flower' or r['gold']<0:continue
        assert qt.encode(r['text']).ids==r['ids']
        rows.append(dict(domain=r['group'],obj=r['obj'],family=r['family'],label=r['label'],part=r['part'],form=r['form'],slot=int(r['key'].split(':')[-1]),template=r['order'],gold=r['gold'],text=r['text']))
        q.append(sc[i])
    ids=[tok.encode(r['text']).ids for r in rows]
    assert len(rows)==2476
    ref=read(R/'glm.json')['rows'][:1][0];ids.append(ref['ids'])
    write(s.out/'pool.json',dict(files=files,rows=rows,ids=ids))
    np.save(s.out/'qwen.npy',np.stack(q))
    x,last=inputs(ids)
    s.init_scores()
    logs=[]
    for j in range(40):
        with s.layers(j)as L:
            rec=[]
            for z,end in zip(x.split(24),last.split(24)):
                y,u=s.tapped(L[0],z)
                en=u.square().sum(-1)
                rec.append(en[:,:3]/(en*(t.arange(s.W,device='cuda')<=end[:,None])).sum(1,keepdim=True))
                z.copy_(y)
            logs.append(t.cat(rec).cpu().numpy())
        if j%2==0:s.log('block '+str(j),4+int(2.35*j))
    y=s.score(x,last).cpu().numpy()
    err=float(abs(y[-1]-np.load(R/'gg1/base.npy')[0,0,0]).max())
    assert err<.001 and np.isfinite(y).all(),err
    write(s.out/'check.json',dict(err=err,width=s.W))
    np.savez(s.out/'glm.npz',scores=y[:-1],start=np.stack(logs))
if __name__=='__main__':start(run)
