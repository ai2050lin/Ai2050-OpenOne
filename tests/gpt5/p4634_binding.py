from p4634_score import *
def evaluate(pp,rr,y):
    ix=np.array([[2*i for i in pair]for pair in pp]);o=np.array([r['gold']for r in rr])
    assert (o[ix[:,0]]==o[ix[:,1]]).all()
    fam=np.array([rr[i]['group']for i in ix[:,0]])
    gen=np.array([rr[i]['genus']for i in ix[:,0]])
    def agg(v,mask):
        if not mask.any():return [0,0,0,None]
        g,h=gen[mask],fam[mask]
        ff=[h[g==i][0]for i in sorted(set(g))]
        return [int(mask.sum()),len(set(g)),len(set(h)),ci34(ff,cluster(g,v[mask]))]
    h=y-y.mean(-1,keepdims=True)
    good=h[0,1::2].argmax(-1)==o
    passed=(good[ix]&good[ix+1]).all(1)
    allp=np.ones(len(ix),bool)
    def compare(x):return contrast(x[ix],x[ix+1])
    w=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([r['names'][1]for r in rr]).toarray()
    chars=compare(w)
    L=np.array([r['length'][1]for r in rr])
    tie=(abs(chars)<1e-10)&((abs(L[ix]-L[ix[:,::-1]+1])-abs(L[ix]-L[ix+1])).sum(-1)==0)
    out=dict(n=len(pp),nGood=int(good.sum()),char=agg(chars,allp),raw=agg(compare(h[0,1::2]),allp))
    for j,name in enumerate(['fixed','itself']):
        d=(h[1:,j::2]-h[0,j::2]).transpose(1,0,2)
        v=compare(d)
        out[name]=dict(all=agg(v,allp),good=agg(v,passed),tie=agg(v,tie),both=agg(v,passed&tie),vsChars=agg(v-chars,allp),per=v.tolist())
    return out
@t.no_grad()
def run(rows):
    pool=read(D/'pool.json')
    facts=[o for o in read(D/'facts.json')['facts']if o['tag']=='011']
    uu=sorted(set(i for o in facts for i in o['ids']))
    pp=[[uu.index(i)for i in o['ids']]for o in facts]
    assert len(uu)==79 and len(pp)==159
    rr=[];a=rows[0]['names'][0];u,v=frames[1]
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda u:tok.encode(u).ids
    for i in uu:
        o=pool[i]
        for b in o['names']:
            ids=[enc(u+x+v)for x in [a,b]]
            assert all(enc(u)+enc(x)+enc(v)==r for x,r in zip([a,b],ids))
            rr.append(dict(id=o['id'],names=[a,b],length=[len(enc(a)),len(enc(b))],ids=ids,start=len(enc(u)),group=o['family'],genus=o['genus'],gold=o['gold']))
    write(s.out/'design.json',dict(pairs=pp,rows=rr,source=sha(D/'facts.json')))
    x,last,start,stop=inputs(rr)
    for j in range(8):
        s.fwd(x,j,32);s.log('names B'+str(j),2*(j+1))
    z=x.repeat(4,1,1,1);del x
    for j in range(8,14):
        with s.layers(j)as ls:
            for k in range(4):
                for i in range(0,len(last),32):
                    w=slice(i,i+32)
                    z[k,w]=change(ls[0],z[k,w],start[w],stop[w],k)if k else s.block(ls[0],z[k,w])
        s.log('names B'+str(j),16+(j-7)*4)
    r=t.arange(s.W,device=last.device)[None,:]
    m=((r>=start[:,None])&(r<stop[:,None]))[:,:,None]
    z[1:]=t.where(m,z[1:],z[0])
    for j in range(14,40):
        s.fwd(z.flatten(0,1),j,40);s.log('binding B'+str(j),41+int((j-13)*2.2))
    y=t.stack([s.score(v,last)[:,:11] for v in z]).cpu().numpy().astype(float)
    valid('test1')
    ii=read(F/'test1/audit.json')['ix']
    ref=np.load(F/'test1/y.npy')[0,next(j for j,i in enumerate(ii)if rows[i]['frame']==1 and not rows[i]['tf'])]
    e=float(abs(y[0,::2]-ref).max())
    assert e<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    out=evaluate(pp,rr,y);out['error']=e
    write(s.out/'summary.json',out)
if __name__=='__main__':launch34(run)
