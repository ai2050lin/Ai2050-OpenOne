from p4641_base import *
import psutil,ctypes
A=P/'p4642'
def mem():
    v=(ctypes.c_uint64*8)();v[0]=64;assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(v))
    return [round(u/2**20,1)for u in [psutil.Process().memory_info().rss,v[2],v[4]]]
def prepare42():
    check_write(A,3<<30);assert not (A/'seal.json').exists()
    assert sha(Z/'final.json')=='f11d5f862ad8c86edfc2ee8c287f9d30a1ebc41d23e31694b0d873013edb1023'
    for p in [Z,M]:
        for k,h in read(p/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    files=read(Z/'seal.json')
    for k,h in read(R/'seal.json').items():
        if 'glm4-9b' in k or k.endswith(('glm.json','qwen.json')):files[k]=h
    for k,h in files.items():
        if 'model-'in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    r=read(M/'design.json')['rows'];tokens=[Tokenizer.from_file(str(p/'tokenizer.json')) for p in [Q,G]]
    panel=[]
    for i in range(0,len(r),4):
        if len(r[i+2]['name'].split())<2:continue
        pair=[]
        for j in (i,i+2):
            idx=j+int(not r[j]['train']);v=r[idx];name=v['name'];left,right=name.rsplit(' ',1)
            rec=dict(v,index=idx,two=len(name.split())==2)
            for tag,tok in zip(['qwen','glm'],tokens):
                enc=lambda name:tok.encode(name,add_special_tokens=False).ids
                pre=tok.encode('Species record\n').ids
                l=enc(left);e=enc(' '+right);n=len(l+e)
                ids=tok.encode(v['text']).ids
                assert l+e==enc(name) and ids==pre+l+e+enc(v['text'].split(name,1)[1])and len(ids)<=22
                if tag=='qwen':assert v['ids']==ids
                if tag=='glm':assert ids[:2]==[151331,151333]
                rng=np.random.default_rng(4642000+idx)
                rec[tag]=dict(ids=ids,start=len(pre),end=len(pre)+n,k=len(e),random=sorted(rng.choice(n,len(e),replace=False).tolist()))
            pair.append(rec)
        panel+=pair
    write(A/'panel.json',panel)
    print(Counter((v['train'],v['two'])for v in panel),mem())
    for v in [A/'protocol.md',A/'panel.json',M/'final.json',Z/'final.json',Path(__file__),*A.parent.parent.glob('p4641*.py')]:
        files[str(v.relative_to(ROOT))]=sha(v)
    write(A/'seal.json',files)
def valid42(k):
    d=A/k
    for p,h in read(d/'done.json').items():assert sha(d/p)==h,p
    return d
def launch42(fn):
    old.L=A
    log=s.log
    def monitor(x,y):
        t.cuda.empty_cache();log(x+' rss-free-commitMiB='+str(mem()),y)
    s.log=monitor
    def run():
        for k,h in read(A/'seal.json').items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f);p['scripts']={v.name:sha(v)for v in A.parent.parent.glob('p4642*.py')};write(f,p)
        assert len(s.cols)==11 and s.cols==read(R/(s.tag+'.json'))['colors']
        s.init_scores();fn(read(A/'panel.json'))
    old.start(run)
if __name__=='__main__':prepare42()
