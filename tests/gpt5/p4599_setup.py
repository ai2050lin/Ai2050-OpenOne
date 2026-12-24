from p4598_score import *
D98=D;D=P/'p4599'
prior99='d81002ddfbdb492d3bd28ed92350c17048d45f2024add077f9dc14ea0a4e5388'
suffix='Usual floral hue'
def guard99():
    check_write(D,10*2**30)
    check(D98/'final.json',prior99)
    for k,v in jsonread(D98/'final.json')['files'].items():check(ROOT/k,v)
    checkseal()
def material():
    panel=jsonread(D98/'panel.json');R=panel['rows'];cases=list(panel['main'])
    used=set()
    for z in panel['aliases']:
        if not z['genus'] or used.intersection((z['t'],z['w'])):continue
        a,h=z['t'],z['w']
        need(R[a]['genus']==R[h]['genus']and R[a]['gold']==R[h]['gold'] and R[a]['id']!=R[h]['id'],'same')
        used.update([a,h]);cases.append(dict(a=a,b=h))
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    rows=[]
    for q,c in enumerate(cases):
        for k in 'ab':
            r=R[c[k]];text='Plant catalog.\nSpecies\n'+r['name']+'\n'+suffix+': "'
            ids=tok.encode(text).ids
            need(ids[:-7]==r['inputs'][0][:-7] and ids[-7:]!=r['inputs'][0][-7:],'prefix')
            rows.append(dict(id=r['id'],name=r['name'],family=r['family'],form=r['form'],gold=r['gold'],src=c[k],text=text,ids=ids,end=r['end'],pair=q))
        v,w=rows[-2:]
        need(v['end']==w['end'] and v['family']==w['family'] and v['form']==w['form'] and (v['gold']!=w['gold'])==(q<345),'match')
    need(len({tuple(r['ids'][-7:])for r in rows})==1,'suffix')
    return rows
def loc(rr):
    return np.array([(v['src'],j)for v in rr for j in range(v['end']-5)])
def origin(rr):
    lens=np.array([len(q['token']) for q in jsonread(D98/'panel.json')['rows']])
    im=loc(rr)
    return np.r_[0,lens.cumsum()][im[:,0]]+im[:,1]
def estimate99(rr):
    R,n,i,j,f,H,U=data98()
    X=raw(D98/'test1/local',8)
    m=len(H[8])
    # P4598 branch uses true training starts and evaluates held queries without fitting held data.
    l,v,g=branch(i,j,f,np.concatenate([H[8],X]),H[8],H[14])
    ind=origin(rr);w=g[m:][ind,None];q=X[ind]
    l=l[m:][ind]-q;v=v[m:][ind]-q
    dyn=l+w*(v-l)
    rng=np.random.default_rng(4599)
    s=loc(rr);lengths=np.array([r['end']-5 for r in rr]);off=np.r_[0,lengths.cumsum()]
    sh=np.empty_like(dyn)
    for k in np.unique(lengths):
        ids=np.flatnonzero(lengths==k);rng.shuffle(ids)
        for a,h in zip(ids,np.roll(ids,1)):sh[off[a]:off[a+1]]=dyn[off[h]:off[h+1]]
    return dict(local=l,fixed=v,dynamic=dyn,shuffled=sh)
def freeze():
    guard99();need(not (D/'seal.json').exists(),'sealed')
    rr=material();print(clock(),len(rr),len(set(v['family']for v in rr[690:])),flush=True)
    save(D/'panel.json',dict(rows=rr,nmain=345,suffix=suffix,source=sha(D98/'panel.json')))
    pred=estimate99(rr)
    for k,v in pred.items():
        need(np.isfinite(v).all(),'finite');np.save(D/(k+'.npy'),v)
    files=[D/k for k in ('protocol.md','panel.json')]+[D/(k+'.npy')for k in pred]+[Path(__file__),D98/'final.json']
    save(D/'seal.json',dict(inputs={v.resolve().relative_to(ROOT).as_posix():sha(v)for v in files},time=clock()))
    print(clock(),'sealed',pred['local'].shape)
if __name__=='__main__':freeze()
