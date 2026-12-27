"""Read-only re-evaluation of scores, frozen features, replay, overlap and forecast timing."""
from p4687_panel import *
import csv
def validate(tag):
    test=B/tag[0]
    r=read(B/f'{tag}_test.json')
    tok=Tokenizer.from_file(str((G if tag=='glm' else Q)/'tokenizer.json'))
    for row in r:assert row['ids']==tok.encode(row['text']).ids
    doc=P/f'p4609/{tag}.json'
    for label,tokens in zip(colors,read(doc)['colors'],strict=True):
        assert all(tok.decode([i]).lower().strip().replace('grey','gray')==label for i in tokens)
    lock=read(test/'locked.json')
    assert lock['digest']==sha(test/'forecast.npz')and lock['train']==sha(B/(tag[0]+'t')/'done.json')
    for dx,hx in lock['features'].items():assert sha(test/dx)==hx
    log=(test/'progress.log').read_text()
    assert log.index(' B13 ')<log.index(' forecast-locked ')<log.index(' B14 ')
    raw=np.load(test/'arms.npz')
    oldz=np.load(prior86/tag[0]/'arms.npz')
    ar=np.arange(768)
    ids=ar[ar%12<4]
    ref=raw['natural']
    assert np.isfinite(ref).all()
    assert np.array_equal(ids,raw['rec'])
    target=np.array([r[i]['wrong']if r[i]['matched']['wrong']else i for i in ids])
    assert np.array_equal(target,raw['donor'])
    errs={}
    for key,v in [('0000',ref[ids]),('1110',ref[target])]:
        errs[key]=float(abs(raw[key]-v).max())
    pk=ids[(ids<48*12)&(ids%4<2)]
    prev=pk//12*8+pk%2
    for key,ok in [('0000','base'),('0001','14_C')]:
        errs['repeat'+key]=float(abs(raw[key][(ids<48*12)&(ids%4<2)]-oldz[ok][prev]).max())
    assert max(errs.values())<.005,errs
    with (B/f'{tag}_atlas.csv').open(encoding='utf-8-sig')as f:sheet=list(csv.DictReader(f))
    stat=read(B/f'{tag}_stats.json')
    interaction=raw['1101'].astype(float)-raw['1100']-raw['0001']+raw['0000']
    assert len(sheet)==256
    for k,line in enumerate(sheet):
        assert int(line['index'])==ids[k]
        if ids[k]!=target[k]:assert abs(float(line['KV'])-interaction[k].std())<.00001
        competitors=set(range(11))-{int(line['source']),int(line['goal'])}
        assert int(line['third'])==max(competitors,key=raw['0001'][k].__getitem__)
    rawpred=np.load(test/'forecast.npz')['14'][:,1]
    u=interaction-interaction.mean(1,keepdims=True)
    mask=(ids!=target)&(ids%4>=2)
    for x in [u,rawpred]:
        for j in [2,3]:
            sub=mask&(ids%4==j)
            x[sub]-=x[sub].mean(0)
    improvement=1-np.sum((rawpred[mask]-u[mask])**2)/np.sum(u[mask]**2)
    assert abs(improvement-stat['prediction']['1']['14']['gain'][1][0])<.00002
    print(tag,errs,improvement)
    return dict(errors=errs,scoreSource=sha(doc),gain=improvement)
if __name__=='__main__':
    data={tag:validate(tag)for tag in (sys.argv[1:]or models)}
    if len(data)==2:write(B/'recheck.json',data)
