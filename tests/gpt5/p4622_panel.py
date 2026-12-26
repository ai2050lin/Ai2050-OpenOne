from p4622_base import *
def main():
    check_write(U,1<<23)
    rr=read(U/'rows.json')+read(L/'rows.json')[:200]
    old=rr[612:]
    assert len(set(r['family']for r in old))==12 and not(set(r['family']for r in old)&set(r['family']for r in rr[:612]))
    assert np.all(g[:50]==9)
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));ids=[]
    for r in rr:
        tail=['Typical blossom color: "','Typical foliage color: "','Usual arrangement of leaves:'][r.get('attr',0)]
        text=r['text'].rsplit('\n',1)[0]+'\n'+tail;tid=tok.encode(text).ids
        assert tid[:r['end']]==r['ids'][:r['end']]
        r.update(ids=tid,text=text,q=12)
    for z,i in enumerate(test):
        key=lambda j:hashlib.sha256(('4622/%s/%s'%(i,j)).encode()).digest()
        group=sorted(set(families[:50]),key=key)[:3]
        picks=[min(np.flatnonzero(families[:50]==j),key=key)for j in group]
        ids.append(np.r_[z*12+np.arange(12),612+(4*np.array(picks)[:,None]+np.arange(4)).flatten()].tolist())
    write(U/'cross.json',dict(rows=rr,indices=ids))
    write(U/'cross-lock.json',dict(time=time.strftime('%F %T'),files={p.name:sha(p)for p in [U/'cross.json',U/'cross.md']}))
    print(max(len(r['ids'])for r in rr),len(set(np.array(ids)[:,12:].flatten())),len(set(families[(np.array(ids)[:,12:].flatten()-612)//4])))
if __name__=='__main__':main()
