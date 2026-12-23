"""Zero-copy reuse of natural BF16 layers and a small per-example query intervention record."""
from p4566_material import *
def export(tag):
    d=DIR/tag/'local'
    check_write(DIR,512*2**20)
    idx=jsonread(d/'index.json')
    need(idx['state']=='completed' and tag=='cuda1','stage')
    check(d/'field.npz',idx['files']['field.npz'])
    plan=jsonread(d.parent/'offline_plan.json')
    check(DIR/'material.json',plan['dependencies']['material'])
    g=jsonread(DIR/'material.json')
    r=g['rows'];n=len(r);f=np.load(d/'field.npz')
    dest=DIR/'atlas';dest.mkdir()
    rows=[{k:v for k,v in x.items()if k!='ids'} for x in r]
    units=[('hs',5120),('gate',17408),('z',17408)]
    feats=['route','score','power','trace','phase']
    arrays=[f[k]for k in feats]
    info={k:list(a.shape[1:])for k,a in zip(feats,arrays)}
    doc=dict(schema='color_object.v1',snapshot=plan['snapshot']['model_snapshot'],tokenizer=plan['snapshot']['tokenizer_sha256'],run=sha(d/'index.json'),parent=PRE,plan=idx['plan'],
         rows=rows,colors=g['colors'],donors=g['donors'],features=info,arms=plan['design']['arms'],order=units,traceBlocks=[12,13,16,19,28,34,39])
    with (dest/'queries.bin').open('xb') as fp:
        for a in range(0,n,64):
            np.concatenate([x[a:a+64].reshape(len(x[a:a+64]),-1)for x in arrays],1).astype('<f4').tofile(fp)
    doc['record']=(dest/'queries.bin').stat().st_size//n
    mm=np.memmap(dest/'queries.bin',dtype='u1',mode='r',shape=(n,doc['record']))
    checks=[hashlib.sha256(x)for x in mm]
    total=doc['record']
    for l in range(20):
        for mode,width in units:
            total+=width*4
            key=mode+str(l)+'.npy'
            for path,start,count,full in [(d,0,2624,2624),(OLD/'capture/local',2624,1336,2648)]:
                check(path/key,jsonread(path/'index.json')['files'][key])
                a=np.load(path/key,mmap_mode='r')
                need(a.shape==(full,2,width)and a.offset==128 and a.dtype==np.int16 and a.flags.c_contiguous,key)
                for j,x in enumerate(a[:count]):checks[start+j].update(x)
        print(clock(),'index',l+1,'/20',flush=True)
    for row,h in zip(rows,checks):row['sha']=h.hexdigest()
    doc['bytes']=total
    save(dest/'objects.json',doc)
    save(dest/'index.json',dict(script=sha(Path(__file__)),end=clock(),files={v.name:sha(v)for v in dest.iterdir()}))
    print(sha(dest/'objects.json'),doc['record'],doc['bytes'],info)
if __name__=='__main__':export(sys.argv[-1])
