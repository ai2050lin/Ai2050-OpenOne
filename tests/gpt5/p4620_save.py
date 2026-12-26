from p4620_geometry import *
cases=[58,80]
def material(rr):
    assert read(B/'report.json')['all']['ids']==cases
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));rows=[]
    tails=[['The color of the blooms is: "','The color of the leaves is: "','Leaf arrangement along the stem:'],['Blossom color: "','Foliage color: "','Phyllotaxis:']]
    for k,seq in enumerate(tails):
        for j,r in enumerate(rr[:852]):
            if k and (j>=612 or r['pair']not in cases):continue
            tail=seq[r['attr']]
            text=r['text'].rsplit('\n',1)[0]+'\n'+tail
            ids=tok.encode(text).ids
            if j<612:assert ids[:r['end']]==r['ids'][:r['end']]
            rows.append(dict(r,text=text,ids=ids,q=k+8))
    for i in cases:
        for j in [0,852]:rows.extend(rr[j+12*(i-50):j+12*(i-50)+12])
    assert len(rows)==924
    return rows
@t.no_grad()
def run(rr):
    rows=material(rr);write(s.out/'test.json',rows)
    files=source();coef=np.load(B/'solver.npz')['coeff'][2]
    w=files[1].shape[3]
    with s.layers(19)as ls:
        for i in cases:
            z=i-50;h,grad,_,_=fetch(z,files)
            _,a=s.tapped(ls[0],h)
            x=a[:,:w].flatten(0,1)
            vec=t.tensor(coef[z],device='cuda',dtype=t.float32)
            d=t.zeros((2,12,w,s.H),device='cuda')
            for j,k in enumerate(src):
                d[:,4*k:4*k+4]+=vec[:,4*j:4*j+4,None,None]*grad[4*j:4*j+4]
            np.savez(s.out/f'pair{i}.npz',X=x.cpu().numpy(),D=d.flatten(1,2).cpu().numpy())
            s.log('factor '+str(i),45 if i==58 else 90)
    write(s.out/'source.json',dict(cases=cases,sha=sha(B/'solver.npz'),qHash=sha(s.out/'test.json'),width=max(len(r['ids'])for r in rows)))
if __name__=='__main__':start20(run)
