from p4619_verify import *
B=P/'p4620'
def setup():
    check_write(B,13<<30)
    assert not (B/'seal.json').exists()
    assert sha(N/'final.json')=='67520582bef5ac3730bd1d0eff439f2b59bc3054b053f64431dd0817abc0ec36'
    files={**read(N/'seal.json'),**read(N/'final.json')['files']}
    for k,h in files.items():
        assert sha(ROOT/k)==h,k
        if 'model-' in k:print(time.strftime('%T'),k)
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    rr=[];old=read(L/'rows.json')
    attrs=[v for v in read(N/'rows.json')[408:]if v['kind']=='leaf_phyllotaxis'and v['frame']==0 and v['answer']>=0]
    for q,questions in enumerate([['Flower color: "','Leaf color: "','Leaf arrangement:'],['Color of its flowers: "','Color of its foliage: "','Arrangement of leaves on the stem:']]):
        for i in test:
            for k,tail in enumerate(questions):
                for j in range(4):
                    r=old[4*i+j];text=r['text'].rsplit('\n',1)[0]+'\n'+tail
                    ids=tok.encode(text).ids
                    assert ids[:r['end']+1]==r['ids'][:r['end']+1]
                    if q==0 and k<2:assert ids==old[4*i+j+404*k]['ids']
                    rr.append(dict(r,text=text,ids=ids,attr=k,q=[5,7][q]))
        for r in attrs:
            text='Guide\nRecord\nPlant profile.\nName\n'+r['name']+'\n'+questions[2]
            rr.append(dict(r,text=text,ids=tok.encode(text).ids,attr=2,q=[5,7][q]))
    assert len(rr)==1704
    write(B/'rows.json',rr)
    for f in [B/'protocol.md',N/'final.json',B/'rows.json',Path(__file__)]:
        files[str(f.relative_to(ROOT))]=sha(f)
    write(B/'seal.json',files)
    print(time.strftime('%T'),len(rr),max(len(v['ids'])for v in rr))
def start20(fn):
    def wrapper():
        f=s.out/'plan.json';p=read(f);p['code20']={u.name:sha(u) for u in B.parent.parent.glob('p4620_*.py')}
        write(f,p)
        s.cols=s.cols+read(N/'words.json')['ids'][-2:];s.init_scores()
        assert len(s.cols)==13
        assert sha(B/'rows.json')==read(B/'seal.json')[str((B/'rows.json').relative_to(ROOT))]
        fn(read(B/'rows.json'))
    engine.B=B
    engine.start(wrapper)
if __name__=='__main__':setup()
