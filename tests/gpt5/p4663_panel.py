from p4609_panel import ROOT,P,R,G,Q,check_write,read,write,sha,Tokenizer
from pathlib import Path
import time
B=P/'p4663'
src=P/'p4660'
old=P/'p4662'

def prepare():
    check_write(B,6<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'sources.json').exists()
    audit=read(old/'audit.json')
    assert sha(src/'final.json')==audit['source']
    assert sha(old/'index.json')==audit['files']['index.json']
    files=read(src/'final.json')['files']
    def check(p):
        assert sha(p)==files[str(p.relative_to(ROOT))]
    check(src/'seal.json')
    sources={}
    for k,h in read(src/'seal.json').items():
        if k.startswith('models') or 'p4609' in k or 'p4612_base' in k:
            print(time.strftime('%T'),k,flush=True)
            assert sha(ROOT/k)==h,k
            sources[k]=h
    book=read(old/'index.json')
    targets=sorted(map(int,book['strict']))
    assert len(targets)==38
    donors=[]
    for i in targets:
        same=set(book['strict'][str(i)]) & set(book['strict'][str(i^1)])
        donors.append(min(same,key=lambda j:(donors.count(j),j)))
    train=[i for i in range(128) if i not in targets]
    assert len(train)==90
    panel=read(src/'panel.json')
    check(src/'panel.json')
    table=dict(items=book['items'],targets=targets,donors=donors,discovery=train,
               controls=book['strict'],panel=panel)
    write(B/'design.json',table)
    for tag,folder in [('qwen',Q),('glm',G)]:
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        path=src/(tag+'.json')
        check(path)
        rows=read(path)
        out=[]
        for lang in range(2):
            base=rows[lang*662:(lang+1)*662]
            out.extend(base[::2]+base[1::2])
            for r in base[::2]:
                text=r['text'].replace('\nThe standard color is','\nIts usual color is')
                ids=tok.encode(text).ids
                assert text!=r['text'] and len(ids)==len(r['ids']) and ids[:r['end']]==r['ids'][:r['end']]
                out.append(dict(r,text=text,ids=ids))
        write(B/(tag+'.json'),out)
        done=src/(tag[0]+'2')/'done.json'
        check(done)
        for k in ['h0.npy','h4.npy','h8.npy','scores.npy','write.npy']:
            assert sha(done.parent/k)==read(done)[k]
        for p in (done,path,B/(tag+'.json')):sources[str(p.relative_to(ROOT))]=sha(p)
    for p in (old/'index.json',old/'audit.json',src/'final.json',src/'panel.json',B/'design.json',Path(__file__)):
        sources[str(p.relative_to(ROOT))]=sha(p)
    write(B/'sources.json',sources)
    print('source checks complete',len(sources),flush=True)
if __name__=='__main__':prepare()
