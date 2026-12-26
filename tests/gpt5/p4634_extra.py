from p4634_base import *
def extra():
    check_write(F,10<<30)
    assert not (F/'combined.json').exists()
    rr=read(F/'design.json')['rows']
    table={(r['id'],r['form']):j for j,r in enumerate(rr)if r['frame']==0 and not r['tf']}
    pool=read(D/'pool.json');t0=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda a:t0.encode(a).ids
    target=rr[0]['names'][0];u,v=frames[0]
    def add(i,m):
        o=pool[i];key=(o['id'],m)
        b=o['names'][m]
        if key not in table:
            table[key]=len(rr)
            assert enc(u+b+v)==enc(u)+enc(b)+enc(v)
            rr.append(dict(tag='controls',kind='ctrl',id=o['id'],group=o['family'],genus=o['genus'],gold=o['gold'],frame=0,form=m,tf=0,names=[target,b],length=[len(enc(target)),len(enc(b))],start=len(enc(u)),ids=[enc(u+x+v)for x in [target,b]],text=[u+x+v for x in [target,b]]))
        j=table[key];assert rr[j]['names'][1]==b
        return j
    out={}
    for code in ['011','010']:
        out[code]=[[[add(i,m)for m in [0,1]]for i in d['control']]for d in read(D/'freeze.json')['sets'][code]['groups'].values()]
    print(len(rr),Counter(r['tag'] for r in rr),{k:len(v)for k,v in out.items()})
    assert max(len(a)for r in rr for a in r['ids'])<=22
    write(F/'combined.json',dict(rows=rr,match=out))
    write(F/'extra.json',{p.name:sha(p)for p in [F/'combined.json',F/'protocol.md',F/'prediction.md']})
def combined():
    for k,h in read(F/'extra.json').items():assert sha(F/k)==h
    return read(F/'combined.json')
if __name__=='__main__':extra()
