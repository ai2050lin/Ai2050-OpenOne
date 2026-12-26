from p4654_panel import *
O54=B
B=P/'p4655'
train=[0,3,4,7,1,6]
test=[1,2,5,6]
def prepare():
    check_write(B,12<<30)
    assert not (B/'seal.json').exists()
    assert sha(O54/'final.json')=='5242b1ed9f3c27342dc95fadb17df0585471e8f60365057a12ab5857b39809fc'
    for k,h in read(O54/'final.json')['files'].items():assert sha(ROOT/k)==h
    stamp=read(O54/'seal.json')
    for k,h in stamp.items():
        print(time.strftime('%T'),k,flush=True)
        assert sha(ROOT/k)==h
    q=read(O53/'qualification.json')
    files=[O54/'final.json',Path(__file__),B/'protocol.md']
    for t,folder in zip(tags,[Q,G]):
        old=read(O54/(t+'.json'));tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        items=[]
        for i,o in enumerate(q['items']):
            for k in range(8):
                r=encode(tok,['Object','Item'][k//4]+':\n',o['names'][0],'\n'+['The','Its'][k//2%2]+[' typical',' usual'][k%2]+' color is')
                a=old[i*12+2*(k//4)];j=r['end']
                assert a['end']==j and a['start']==r['start'] and a['ids'][:j+1]==r['ids'][:j+1] and len(r['ids'])==j+5
                if k in train[:4]:assert r==old[i*12+train.index(k)]
                items.append(r)
        write(B/(t+'.json'),items);files.append(B/(t+'.json'))
        cal=np.load(O53/(t[0]+'2b/learn.npz'))['ii']
        assert all(not q['items'][i]['heldout']for i in cal)
        assert len(cal)==90
    for p in files:stamp[str(p.relative_to(ROOT))]=sha(p)
    write(B/'seal.json',stamp)
if __name__=='__main__':prepare()
