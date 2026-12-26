from p4655_panel import *
O55=B
B=P/'p4656'
qual=read(O53/'qualification.json');ds=qual['dirs']
ids=[o['a'] for o in ds];g=np.array([d['block']for d in ds])
match=np.arange(38)^1
blocks=[7,8,13,19,26,31]
edges=[(0,2),(1,3),(0,1),(2,3)]
def prepare():
    check_write(B,12<<30)
    assert not (B/'seal.json').exists()
    assert sha(O55/'final.json')=='c6394f83e417a5608f9dadb1c1c845309f5fdb2a1b7ee355bbdc5e8f43c191c9'
    for k,h in read(O55/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    stamp=read(O55/'seal.json')
    for k,h in stamp.items():
        print(time.strftime('%T'),k,flush=True);assert sha(ROOT/k)==h,k
    files=[B/'protocol.md',Path(__file__),O55/'final.json',O53/'qualification.json']
    for tg,folder in zip(tags,[Q,G]):
        cal=np.load(O55/(tg[0]+'1/cal.npz'))['ii'].tolist()
        assert len(cal)==90 and not set(cal)&set(ids)
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        old=read(O55/(tg+'.json'));rs=[]
        for j,i in enumerate(cal+ids+ids):
            n=qual['items'][i]['names'][int(j>=128)]
            for k in range(4):
                a=encode(tok,('Object'if j<90 else 'Item')+':\n',n,'\n'+['The','Its'][k//2]+[' typical',' usual'][k%2]+' color is')
                assert len(a['ids'])==a['end']+5
                if j<128:assert a==old[8*i+4*(j>=90)+k]
                rs.append(a)
            for u,v in edges:
                a,b=rs[-4+u]['ids'],rs[-4+v]['ids']
                assert len(a)==len(b) and np.where(np.array(a)!=b)[0].tolist()==[len(a)-(4 if v-u==2 else 3)]
        write(B/(tg+'.json'),rs);files.append(B/(tg+'.json'))
        files.extend([O55/(tg[0]+'1/cal.npz'),O55/(tg[0]+'2/scores.npy')])
    for p in files:stamp[str(p.relative_to(ROOT))]=sha(p)
    write(B/'seal.json',stamp)
if __name__=='__main__':prepare()
