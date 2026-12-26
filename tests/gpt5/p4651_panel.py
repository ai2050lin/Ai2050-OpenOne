from p4609_panel import *
L=P/'p4651'
def panel(tag):
    d=read(R/(tag+'.json'))
    out=[]
    for i,p in enumerate(d['pairs']):
        for j in (0,1):
            a,b=j*6,6-j*6
            rows=[d['rows'][16*i+k] for k in (a,a+1,a+3,a+2,b,b+3)]
            out.append(dict(item=p['ab'][j]['id'],cluster=p['family'],target=p['new'],gold=p['gold'],rows=rows))
    tok=Tokenizer.from_file(str((Q if tag=='qwen' else G)/'tokenizer.json'))
    V=P/'p4610'
    rr=read(V/'common1/pool.json')['rows']
    parts=[a for a in read(V/'joint.json')['joint'] if a['group']!='flower']
    for o in parts:
        z=next((k for k in parts if k['gold']==o['gold'] and k['obj']!=o['obj']),next(k for k in parts if k['obj']!=o['obj']))
        i,j,k,h=o['indices']
        other=next(n for n,r in enumerate(rr) if r['obj']==o['obj'] and n not in o['indices'])
        rows=[]
        for n in [i,k,j,other,z['indices'][0],h]:
            r=rr[n];text=r['text'];name=r['label']
            left,sep,right=text.partition(name+'\n')
            assert sep,(name,text)
            ids=tok.encode(text).ids
            off=tok.encode(text).offsets
            ix=[a for a,(l,h) in enumerate(off) if l<len(left)+len(name) and h>len(left)]
            s,e=min(ix),max(ix)+1
            assert tok.decode(ids[s:e]).strip()==name
            rows.append(dict(text=text,ids=ids,start=s,end=e,source=n,gold=r['gold']))
        assert o['gold']!=1
        out.append(dict(item=o['obj']+'-'+str(o['slot']),cluster=o['obj'],target=1,gold=o['gold'],rows=rows))
    assert len(out)==89
    for a in out:
        for r in a['rows']:assert tok.encode(r['text']).ids==r['ids']
    return out
if __name__=='__main__':
    check_write(L,2<<30)
    assert not (L/'seal.json').exists()
    assert sha(R/'seal.json')=='d0d8e58a1501d22674fc4e8c6a3cdcf3de88f76ff929c61301400a216e263b48'
    files=read(R/'seal.json')
    for key,h in read(P/'p4610/final.json')['files'].items():
        if key.endswith(('joint.json','common1/pool.json')):files[key]=h
    for k,h in files.items():
        print(time.strftime('%T'),k,flush=True)
        assert sha(ROOT/k)==h,k
    for tag in ('qwen','glm'):
        pp=panel(tag)
        print(tag,len(pp),max(len(r['ids'])for a in pp for r in a['rows']))
        write(L/(tag+'.json'),pp)
    for path in [L/'protocol.md',L/'qwen.json',L/'glm.json',Path(__file__),*[Path(__file__).with_name(k+'.py') for k in ['p4612_base','p4609_stream','p4469_cuda']]]:
        files[str(path.relative_to(ROOT))]=sha(path)
    write(L/'seal.json',files)
