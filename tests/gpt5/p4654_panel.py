from p4653_panel import *
O53=B
B=P/'p4654'
tags=['qwen','glm']
def prep():
    check_write(B,12<<30)
    assert not (B/'seal.json').exists()
    assert sha(O53/'final.json')=='6c337220462eee09252e2860ece3a2c32cfb97772dd0956337d81bc051f3a0b2'
    for k,h in read(O53/'final.json')['files'].items():assert sha(ROOT/k)==h
    stamp=read(O53/'seal.json')
    for k,h in stamp.items():
        print(time.strftime('%T'),k,flush=True)
        assert sha(ROOT/k)==h
    files=[O53/'final.json',O53/'qualification.json',B/'protocol.md',Path(__file__)]
    for tag,loc in zip(tags,[Q,G]):
        tok=Tokenizer.from_file(str(loc/'tokenizer.json'))
        old=read(O53/(tag+'.json'));rs=[]
        for i in range(0,len(old),2):
            a,b=old[i:i+2]
            for x,y in [(a,a),(a,b),(b,a),(b,b)]:
                pre,n,tail=x['text'].splitlines()
                v=encode(tok,pre+'\n',n,'\n'+y['text'].splitlines()[2])
                assert v['ids']==x['ids'][:x['end']]+y['ids'][y['end']:]
                assert a['start']==b['start']==v['start'] and a['end']==b['end']==v['end']
                assert a['ids'][a['start']:a['end']]==b['ids'][b['start']:b['end']]
                assert len(a['ids'])==len(b['ids'])==len(v['ids'])==v['end']+5
                rs.append(v)
        write(B/(tag+'.json'),rs);files.append(B/(tag+'.json'))
    for p in files:stamp[str(p.relative_to(ROOT))]=sha(p)
    write(B/'seal.json',stamp)
if __name__=='__main__':prep()
