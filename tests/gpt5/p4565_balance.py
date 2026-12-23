"""Post-hoc check of cancellation and raw mass, keeping panel and frame separate."""
from p4565_base import *
def run():
    root=D/'balance'
    check_write(D,8*2**20);root.mkdir()
    source=OUT/'groups.json'
    check(source,'27e9cc0046c545e99e0590cdf71182256e601f7fe963a8a43d6f4a28c34fc132')
    code=Path(__file__)
    save(root/'design.json',dict(time=clock(),code=sha(code),doc=sha(source),exploratory=True,
        question='B12 query. Do large opposite per-head contributions to name-route overlap on P4440 fruit replicate directionally on P4456 equal-length birds?',
        design='Observed fruit H3 negative, H17 and H6 positive. Require same signs separately in each birdEq frame for descriptive transfer. Report all three raw mass means (NP,PN), signs, and failures. This is not a blind test. Other panels and frames for context. No activation intervention or rank search.'))
    g=jsonread(source)
    name='route-1-12'
    offset,length,checksum,stats=g['slices'][name]
    f=OLD/'view/local/route.npy'
    check(f,jsonread(f.parent/'index.json')['files'][f.name])
    raw=np.load(f,mmap_mode='r')[:,12,1,:,0].astype('f8')
    share=raw**2/(raw**2).sum(-1,keepdims=True)
    need(np.isfinite(share).all(),'missing')
    tile=np.memmap(OUT/'tiles.bin',mode='r',offset=offset,dtype='<f4',shape=(15,2,40))
    need(hashlib.sha256(tile.tobytes()).hexdigest()==checksum,'tile')
    results=[]
    for i,group in enumerate(g['groups'][:6]):
        ids=np.asarray(group['cases'])
        values=share[ids]
        diff=np.minimum(values[:,:,0],values[:,:,1])-np.minimum(values[:,:,2],values[:,:,3])
        need(np.max(abs(diff.mean((0,1))-(tile[i,0]-tile[i,1])))<2e-6,'component')
        need(abs(stats[i][4]-diff.sum(-1).mean())<2e-6,'mean')
        for label,ix in [('all',[0,1]),('0',[0]),('1',[1])]:
            byobject=diff[:,ix].mean(1)
            selected=raw[ids[:,ix]]
            d=byobject.mean(0)
            lo,hi=np.quantile(byobject.sum(1),[.1,.9])
            pos=d.clip(min=0).sum();neg=d.clip(max=0).sum()
            rec=dict(group=group['key'],frame=label,n=len(ids),positive=pos,negative=neg,net=d.sum(),p10=lo,p90=hi)
            for h in [3,17,6]:
                rec['H'+str(h)]=d[h]
                rec['H'+str(h)+'SameSign']=int(((byobject[:,h]>0)if h!=3 else(byobject[:,h]<0)).sum())
                rec['H'+str(h)+'MassNP']=selected[:,:,:2,h].mean()
                rec['H'+str(h)+'MassPN']=selected[:,:,2:,h].mean()
            rec['allSigns']=bool(d[3]<0 and d[17]>0 and d[6]>0)
            results.append(rec)
            if label=='all'or i==3:
                print(group['key'],label,np.round(np.array([pos,neg,d.sum(),d[3],d[17],d[6]])*100,3),rec['allSigns'])
    with (root/'summary.csv').open('x',newline='',encoding='utf8')as fp:
        writer=csv.DictWriter(fp,fieldnames=results[0].keys());writer.writeheader();writer.writerows(results)
    save(root/'index.json',dict(state='completed',files={p.name:sha(p)for p in root.iterdir()},end=clock()))
if __name__=='__main__':run()
