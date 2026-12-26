from p4617_base import *
import csv,hashlib,re
from collections import Counter
L=P/'p4618'
source=P/'p4464/source/plants.csv'
def setup18():
    check_write(L,12<<30)
    assert not (L/'seal.json').exists()
    assert sha(J/'final.json')=='c998b05ed061cdf6d33b81c633858a7d5f9f03020714b9d00bca9530986af96b'
    assert sha(source)=='aa30143ed0ed5e35f765961ecc84b0a12ecabfa3ebc5e26cd7d89502252eef1a'
    for k,h in list(read(J/'final.json')['files'].items())+list(read(Z/'seal.json').items()):
        assert sha(ROOT/k)==h,k
        if 'model-' in k:print(time.strftime('%T'),k,flush=True)
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    rr=[]
    def add(name,kind,**kw):
        head='Guide\nRecord\nPlant profile.\nName\n'
        tail={'color':'Flower color','season':'Flowering season','leaf':'Leaf color'}[kind]
        text=head+name+'\n'+tail+': "'
        ids=tok.encode(text).ids;seq=tok.encode(name).ids
        st=len(tok.encode(head).ids)
        assert ids[st:st+len(seq)]==seq
        rr.append(dict(text=text,start=st,end=st+len(seq),ids=ids,kind=kind,name=name,**kw))
    old=read(J/'rows.json')
    for kind in ['color','leaf']:
        for i,p in enumerate(orig['pairs']):
            for j in range(4):
                v=p['ab'][j%2]
                add(v['names'][j//2],kind,pair=i,form=j//2,id=v['id'],family=p['family'])
                r=old[i*8+4+j]
                assert rr[-1]['ids'][:r['end']]==r['ids'][:r['end']] and rr[-1]['end']==r['end']
    with source.open(encoding='utf-8-sig',newline='')as f:src=list(csv.DictReader(f))
    names=['white','yellow','green','purple','spring','summer','fall','winter']
    word=[tok.encode(w).ids for w in names]
    assert all(len(w)==1 for w in word),word
    freq=Counter(' '.join(r['scientific_name'].split()[:2])for r in src if r['rank']=='Species')
    for line,v in enumerate(src,2):
        name=' '.join(v['scientific_name'].split()[:2])
        if v['rank']!='Species' or v['group']not in ('Dicot','Monocot')or not re.fullmatch('[A-Z][a-z]+ [a-z-]+',name)or freq[name]!=1:continue
        if int(hashlib.sha256(('4582/'+name.split()[0]).encode()).hexdigest()[:8],16)%5==0:continue
        hue=v['Flower Color'].lower();season=v['Bloom Period'].split()[-1].lower() if v['Bloom Period'] else ''
        if hue not in names[:4]or season not in names[4:]:continue
        for kind,w in [('color',hue),('season',season)]:
            add(name,kind,id=v['symbol'],line=line,answer=names.index(w)%4,family=v['family'],period=v['Bloom Period'])
    write(L/'rows.json',rr);write(L/'words.json',dict(names=names,ids=word))
    files={str(f.relative_to(ROOT)):sha(f)for f in [source,L/'rows.json',L/'words.json',L/'protocol.md',J/'final.json',Path(__file__)]}
    write(L/'seal.json',files);print('survey',len(rr[808::2]),Counter(r['answer'] for r in rr[809::2]),len(set(r['family']for r in rr[808:])),max(len(r['ids'])for r in rr))
def data18(name):
    d=L/name
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    return d
def launch18(fn):
    def wrapper():
        for f,h in read(L/'lock.json')['files'].items():assert sha(ROOT/f)==h
        p=read(s.out/'plan.json')
        p.update(code={f.name:sha(f)for f in Path(__file__).parent.glob('p4618_*.py')},lock=sha(L/'lock.json'))
        write(s.out/'plan.json',p)
        s.cols=s.cols+read(L/'words.json')['ids']
        s.init_scores();fn(read(L/'rows.json'))
    engine.B=L
    engine.start(wrapper)
if __name__=='__main__':setup18()
