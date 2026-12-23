"""Native index reuse and differentiation. Descriptive, no layer selection or ranking claims."""
from p4569_analyze import *
def decode(m):
    return (m.view('<u2').astype('<u4')<<16).view('<f4')
def run():
    dst=U/'reuse'
    check_write(U,32*2**20)
    dst.mkdir()
    save(dst/'plan.json',dict(script=sha(Path(__file__)),start=clock(),method=
        'Name last piece only, full native squared shares. For each of 4 queries same name other frame, opposite form other frame, and paired wrong same genus and hue opposite form other frame. Wrong mapping P4560. Compare alias minus wrong paired family intervals; exclude zero norm triples, give count. Delta = natural product minus cut product. Exploratory old panel.'))
    files=OLD/'capture/local'
    ix=jsonread(files/'index.json')
    def field(key):
        file=files/(key+'.npy')
        check(file,ix['files'][file.name])
        return decode(np.load(file,mmap_mode='r')[:1336,0])
    path=OLD/'view/local/route.npy'
    check(path,jsonread(path.parent/'index.json')['files'][path.name])
    route=np.load(path,mmap_mode='r')
    hashes=[hashlib.sha256()for _ in range(1336)]
    results=[];example=[]
    need((valid[np.arange(334),k['wrong']]).all(),'matched')
    targets=np.stack([np.arange(1336)^1,np.arange(1336)^3,4*k['wrong'][np.arange(1336)//4]+((np.arange(1336)%4)^3)])
    t0=time.monotonic()
    for l in range(8):
        z=field('z'+str(l))
        cut=np.load(src/('cutZ%d.npy'%l))
        for h,row in zip(hashes,cut):h.update(row)
        for key,raw in [('hs',field('hs'+str(l))),('route',route[:1336,l,0,:,0]),('value',route[:1336,l,0,:,1]),
                        ('head',route[:1336,l,0,:,2]),('gate',field('gate'+str(l))),('z',z),('delta',z-decode(cut))]:
            sq=np.square(raw,dtype=np.float64)
            norm=sq.sum(1)
            sq/=np.maximum(norm[:,None],1e-20)
            ok=(norm>0)&(norm[targets]>0).all(0)
            overlap=np.stack([np.minimum(sq,sq[v]).sum(1)for v in targets])
            owners=ok.reshape(334,4).all(1)&k['ok']
            v=overlap.reshape(3,334,4)
            for tag,mask in tags.items():
                m=owners&mask
                if m.sum()<2:continue
                same,alias,wrong=[est(m,x)[0]for x in v]
                gap,lo,hi=est(m,v[1]-v[2])
                results.append(dict(panel=tag,layer=l,feature=key,n=int(m.sum()),same=same,alias=alias,wrong=wrong,gap=gap,lo=lo,hi=hi))
            for i in range(36,44):
                if ok[i]:
                    example.append(dict(row=i,layer=l,feature=key,same=overlap[0,i],alias=overlap[1,i],
                                        wrong=overlap[2,i],peak=int(np.minimum(sq[i],sq[i^3]).argmax())))
            del sq
        elapsed=time.monotonic()-t0
        line=f'{clock()} layer {l+1}/8 elapsed_s={elapsed:.1f} ETA_s={elapsed*(7-l)/(l+1):.1f}'
        with (dst/'log.txt').open('a')as f:print(line,file=f)
        print(line,flush=True)
    for name,rows in [('reuse',results),('examples',example)]:
        with (dst/(name+'.csv')).open('w',encoding='utf8',newline='')as f:
            c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
    save(dst/'checks.json',[h.hexdigest() for h in hashes])
    save(dst/'index.json',{f.name:sha(f)for f in dst.iterdir()})
if __name__=='__main__':run()
