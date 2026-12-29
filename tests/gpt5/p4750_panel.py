from p4750_sources import *
def pairs():
    a=read(prior/'panel.json');n=len(a)
    hit=[]
    for k in MODELS:
        y=np.load(prior/k/'natural.npz')['logits'][0].reshape(2,2,n,2,15)
        c=y[:,0,:,:,:11].argmax(-1)==np.array([v['color']for v in a])[None,:,None]
        g=y[:,1,:,:,11:].argmax(-1)+11==np.array([v['season']for v in a])[None,:,None]
        hit.append(np.stack([c,g],1))
    h=np.stack(hit);ok=h.all((1,2,4))
    rank=ok.sum(0)*100+h.sum((0,1,2,4))
    out=[]
    for color in range(11):
        ids=sorted([i for i,v in enumerate(a)if v['color']==color],key=lambda i:(-rank[i],i))
        while len(ids)>1:
            ct=Counter(a[i]['season']for i in ids)
            i=max(ids,key=lambda j:ct[a[j]['season']]);ids.remove(i)
            opt=[j for j in ids if a[j]['season']!=a[i]['season']]
            if not opt:break
            j=max(opt,key=lambda j:(int((ok[:,i]&ok[:,j]).sum()),rank[j],a[j]['family']==a[i]['family']))
            ids.remove(j);out.extend([i,j])
    print('pairs',len(out)//2,'old joint',ok[:,out].reshape(3,-1,2).all(2).sum(1))
    return [dict(a[i],old=i,ok=ok[:,i].tolist())for i in out]
def panel(k,items):
    d=read(past/(k+'.json'));d['test']=d['test'][len(d['test'])//2:]
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    d['cols']=read(prior/(k+'.json'))['cols']
    d['probe']=[min(windows[k][0]),min(windows[k][0])+4]
    for q,txt in [('color','\nThe standard flower color is'),('season','\nPeak flowering season is')]:
        rows=[]
        for i,v in enumerate(items):
            for name in v['names']:
                pre='Botany entry: ';text=pre+name+txt;t=tk.encode(text)
                span=[j for j,(l,h)in enumerate(t.offsets)if h>len(pre)and l<len(pre)+len(name)]
                rows.append(dict(ids=t.ids,text=text,N=span,R=list(range(span[-1]+1,len(t.ids)-1)),name=name,gold=v[q],i=i))
        d[q]=rows
    for part in ['train','test','color','season']:
        rows=d[part];print(k,part,len(rows),max(len(r['ids'])for r in rows))
        assert all(r['N']and r['R']and r['gold']==rows[i^1]['gold']and (r['gold']==rows[i^2]['gold'])==(part!='season')for i,r in enumerate(rows))
    write(R/(k+'.json'),d)
if __name__=='__main__':
    if 'seal'in sys.argv:
        fs=[*src.glob('p4750*.py'),*R.glob('*.json'),R/'protocol.md',past/'final.json',prior/'panel.json',*[past/(k+'.json')for k in MODELS],*[prior/k/'natural.npz'for k in MODELS]]
        assert not(R/'seal.json').exists()and len(read(R/'verified.json'))==491
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    else:
        a=pairs();write(R/'pairs.json',a)
        for k in MODELS:panel(k,a)
