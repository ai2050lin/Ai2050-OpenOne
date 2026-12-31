from p4791_bridge import *
def checkbridge():
    m=read(B/'panel.json');d=read(B/'glm/outputs.json');a=read(L/'glm/outputs.json');tr=np.load(B/'glm/trace.npz');doc=read(B/'glm.json')
    keep=list(tr['keep']);idx=keep.index(1925);z=tr['z0'].astype(float);delta=tr['delta'];jumps=[]
    assert len(m)*7==len(d)
    for j in range(29,36):
        h=doc['groups'][str(j)];values=tr[f'group{j}'].astype(float)
        w=col(j,h['G']+h['U']);v=values[:,:4]@w.T
        norm=lambda v:np.linalg.norm(v,axis=1)
        norms=norm(v);expected=np.stack([0*norms,norm(values[:,:2]@w[:,:2].T),norm(values[:,2:4]@w[:,2:4].T),norms,norms],1)
        jumps.append(float((abs(expected[np.arange(len(values)),np.arange(len(values))%5]-values[:,9])/(1+norms)).max()))
    spec=bridge(m,True);outs=[];blocks=[];err=[];pairs=[]
    for root in (L,B):
        v=np.load(root/'glm/trace.npz');labs=list(doc['labels']);ids=[labs.index(y) for y in ('flowering','plant')]
        for k,r in enumerate(lines(L) if root==L else d):
            ii=k//(5 if root==L else 7)
            pairs.append(dict(test=root.name,item=m[ii]['item'],form=m[ii]['form'],name=m[ii]['name'],group=m[ii]['group'],arm=r['arm'],flowering=float(v['labels0'][k,ids[0]]),plant=float(v['labels0'][k,ids[1]]),gap=float(v['labels0'][k,ids[0]]-v['labels0'][k,ids[1]])))
    save(atlas/'content.csv',pairs)
    normw=np.linalg.norm(col(36,[1925]))
    for j,r in enumerate(d):
        i=j//7;b=i*5;x=m[i];s=r['seq'];arm=r['arm']
        assert all(r[k]==spec[j][k] for k in ('row','form','arm','seq','orig'))
        assert tk.decode(r['tokens'],skip_special_tokens=True)==r['text']
        if not j%7:
            assert r['tokens']==a[b]['tokens']
            err.append(max(abs(np.array(r['logit'])-np.array(a[b]['logit']))))
        orig=z[2,s,idx];post=z[2,b,idx]if arm=='rescue'else z[2,b+3,idx] if arm=='swap'else orig
        err.append(abs(abs(post-orig)*normw-delta[j]))
        outs.append(dict(**x,position=len(doc['seq'][s])-1,arm=arm,first=r['tokens'][0],top=r['lead'],runner=tk.decode([r['rival'][0][0]]),logit=r['logit'][0],lead=r['logit'][0]-r['rival'][0][1],gate=z[0,s,idx],up=z[1,s,idx],z=orig,actualZ=post,answer=x['stem']+r['text'],stop=r['stop']))
        if j%7==6:blocks.append({y['arm']:y for y in outs[-7:]})
    stats=dict(n=len(d),run=sha(B/'glm/done.json'),stops=dict(collections.Counter(x['stop']for x in outs)),err=float(max(err)),norm=max(jumps),forms=[])
    print(stats);assert max(err)<.01 and max(jumps)<.0001
    for f in [1,2,3]:
        p=[x for x in blocks if x['raw']['form']==f];q=[x for x in p if damage(x['raw'],x['GU'])]
        exc=ci([abs(x['GU']['z']-x['raw']['z'])-abs(x['match']['z']-x['raw']['z'])for x in p])
        res=dict(f=f,n=len(p),excess=exc,flip=sum(changed(x['raw'],x['GU'])for x in p),d=len(q),match=sum(damage(x['raw'],x['match'])for x in p),restore=sum(recovered(x['raw'],x['rescue'])for x in q),mimic=sum(recovered(x['GU'],x['swap'])for x in q),
          strict=[x['raw']['item']for x in q if recovered(x['raw'],x['rescue'])and recovered(x['GU'],x['swap'])and not recovered(x['GU'],x['match'])and complete(x['match'])])
        print(res);stats['forms'].append(res)
    save(B/'cases.csv',outs);write(B/'conclusion.json',stats)
    with (B/'case_results.jsonl').open('w',encoding='utf8')as fp:
        for x in outs:print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=fp)
    print([(x['arm'],x['gate'],x['up'],x['actualZ'],x['answer'])for x in outs[:7]])
if __name__=='__main__':checkbridge()
