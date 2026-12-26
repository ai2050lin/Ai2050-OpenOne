from p4624_base import *
from itertools import combinations
from collections import Counter
Y=P/'p4625'
def main():
    check_write(Y,16<<30)
    assert not (Y/'seal.json').exists()
    assert sha(Z/'final.json')=='555bac99c69f107c63a0258d1469f4b853828aa0a0f9e9a307e0fe9bf1a80a64'
    files={**read(Z/'seal.json'),**read(Z/'final.json')['files']}
    for k,h in files.items():
        assert sha(ROOT/k)==h,k
        if 'model-' in k:print(time.strftime('%T'),k)
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    enc=lambda a:tok.encode(a).ids
    oldp=panel();pool=read(V/'pool.json')
    scores=np.load(V/'screen1/scores.npy')
    seen={i for p in oldp for i in p['ids']}
    use=[i for i,p in enumerate(pool)if i not in seen and p['gold']==9 and (scores[i,:,:11].argmax(-1)==9).all()]
    def cost(ab):
        a,b=[pool[i]for i in ab]
        l=[abs(len(enc(x))-len(enc(y)))for x,y in zip(a['names'],b['names'])]
        return (sum(z!=0 for z in l),sum(l),a['genus']!=b['genus'],key(ab))
    new=[]
    for a,b in sorted(combinations(use,2),key=cost):
        if a in seen or b in seen or pool[a]['family']!=pool[b]['family']:continue
        seen.update([a,b]);new.append([a,b])
    blocks={}
    for tag,pairs,tail in [('fit',[p['ids']for p in oldp if p['gold']==9],'\nBlossom color: "'),('test',new,'\nColor of the blooms: "')]:
        rr=[]
        for a,b in pairs:
            names=[pool[i]['names'][j]for j in (0,1)for i in (a,b)]
            ids=[enc(prefix+x+tail) for x in names]
            assert all(seq==enc(prefix)+enc(x)+enc(tail)for x,seq in zip(names,ids))
            assert len(enc(tail))==7 and max(map(len,ids))<=28
            rr.append(dict(names=names,tokens=ids,ids=[a,b],family=pool[a]['family'],same=pool[a]['genus']==pool[b]['genus'],lens=[len(enc(x))for x in names],tail=tail))
        for i,r in enumerate(rr):
            r['foreign']=min((j for j,x in enumerate(rr)if x['family']!=r['family']),key=lambda j:key((i,j)))
        blocks[tag]=rr
        print(tag,len(rr),len(set(r['family']for r in rr)),sum(r['same']for r in rr),sum(r['lens'][j]==r['lens'][j+1]for r in rr for j in [0,2]))
    assert not set(x for r in blocks['fit']for x in r['names'])&set(x for r in blocks['test']for x in r['names'])
    write(Y/'design.json',blocks)
    for f in [Y/'protocol.md',Y/'design.json',Z/'final.json',Path(__file__)]:
        files[str(f.relative_to(ROOT))]=sha(f)
    write(Y/'seal.json',files)
def launch(fn):
    def run():
        p=s.out/'plan.json';d=read(p);d['code25']={f.name:sha(f)for f in Y.parent.parent.glob('p4625_*.py')};write(p,d)
        assert sha(Y/'design.json')==read(Y/'seal.json')[str((Y/'design.json').relative_to(ROOT))]
        fn()
    engine.B=Y;engine.start(run)
def valid25(tag):
    d=Y/tag
    assert read(d/'plan.json')['seal']==sha(Y/'seal.json')
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    return d
def init(rr):
    x,e=engine.inputs([z for r in rr for z in r['tokens']]+[[0]*28])
    return x[:-1],e[:-1]
if __name__=='__main__':main()
