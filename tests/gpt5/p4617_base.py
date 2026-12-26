from p4616_base import *
J=P/'p4617'
def setup():
    check_write(J,12<<30);assert not (J/'seal.json').exists()
    assert sha(Z/'final.json')=='df7ddaf7ffc9630acd2645521e2acd339ee870b7d83034be28f54c44bbc63ed0'
    docs=read(Z/'final.json')['files']
    for k,h in list(docs.items())+list(read(Z/'seal.json').items()):
        assert sha(ROOT/k)==h,k
        if 'model-' in k: print(time.strftime('%T'),k,flush=True)
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));rr=[]
    for i,p in enumerate(orig['pairs']):
        for q in [0,4]:
            for j in [0,6,3,9]:
                row=orig['rows'][16*i+j];b=row['form']
                plant=p['ab'][int(j>=6)]
                name=plant['names'][b]
                assert row['id']==plant['id']
                pre,post=row['text'].split(name)
                if q==4:pre,post='Plant profile.\nName\n','\nUsual color of the flowers: "'
                pre='Guide\nRecord\n'+pre
                ids=tok.encode(pre+name+post).ids
                st=len(tok.encode(pre).ids);en=st+len(plant['token'][b])
                assert ids[st:en]==plant['token'][b]
                rr.append(dict(row,text=pre+name+post,ids=ids,start=st,end=en,pair=i,q=q))
    write(J/'rows.json',rr)
    files={f.relative_to(ROOT).as_posix():sha(f) for f in [J/'rows.json',J/'protocol.md',Z/'final.json',Path(__file__),Path(__file__).with_name('p4616_base.py')]}
    files[str((J/'protocol.md').relative_to(ROOT))]=sha(J/'protocol.md')
    write(J/'seal.json',files);print(len(rr),max(len(x['ids'])for x in rr))
def verified(name):
    d=J/name
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    return d
def launch(fn):
    def wrapper():
        for f,h in read(J/'lock.json')['files'].items():assert sha(ROOT/f)==h
        plan=read(s.out/'plan.json')
        plan.update(code={f.name:sha(f)for f in Path(__file__).parent.glob('p4617_*.py')},lock=sha(J/'lock.json'))
        write(s.out/'plan.json',plan)
        s.init_scores();fn(read(J/'rows.json'))
    engine.B=J
    engine.start(wrapper)
if __name__=='__main__':setup()
