"""Per-case behavior, direction and forecast tables. Additional descriptive controls."""
from p4724_score import *
def analyze(tag):
    p=R/tag;d=read(R/f'{tag}.json')
    ds,sels=subsets(tag,d)
    z=np.load(p/'test.npy').astype(float)
    forecast=np.load(p/'forecast.npz')
    w=target(ds,z)
    records=d['records'];start=len(records)-len(ds)
    trace=np.load(p/'trace.npy')
    names='G_norm U_norm full_norm cosGU cosGfull cosUfull G_other_query U_other_query full_other_query'.split()
    def data(f):return f.open('w',encoding='utf8',newline='')
    with data(p/'atlas.csv')as file:
        wr=csv.writer(file)
        wr.writerow(['block','pair','form','panel','ending','task',*names])
        for k,layer in enumerate(trace):
            for j,r in enumerate(records):
                for f,q in itertools.product(range(2),repeat=2):
                    wr.writerow([k,r['i'],r['form'],r['split'],f,q,*layer[j,f,q]])
    with data(p/'endpoints.csv')as file:
        wr=csv.writer(file)
        wr.writerow(['pair','form','side','ending','task','row','competitor','operation','winner','correct','margin','predicted_h14_winner','predicted_h14_margin'])
        yh=forecast['h14']
        for i,r in enumerate(ds):
            for j,f,q in itertools.product(range(2),repeat=3):
                row=8*(i+start)+j*4+f*2+q
                a,b=limits[q];gold=pairs[r['i']]['pair'][j]['gold'][3*q]
                ww=w[i,j,f,q]
                for key,op in enumerate(arms):
                    if op=='other_name' and not pairs[r['i']]['dual']:continue
                    y=z[key,i,j,f,q];est=yh[key,i,j,f,q]
                    winner=vocab[a+y[a:b].argmax()]
                    wr.writerow([r['i'],r['form'],j,f,q,row,vocab[ww.argmin()],op,winner,int(winner in gold),y@ww,vocab[a+est[a:b].argmax()],est@ww])
    flags=collections.defaultdict(dict)
    for j,line in enumerate((p/'case_results.jsonl').read_text('utf8').splitlines()):
        row=d['rows'][j];u=json.loads(line)
        if row['i']<140:continue
        flags[(row['i'],row['q'])][row['form'],row['side'],row['fmt']]=u['pred']
    both=[]
    with data(p/'eligibility.csv')as file:
        wr=csv.writer(file)
        wr.writerow(['pair','query','different','names','aliases','truth','latin','genus','unknown','alias','latin_all','dual_all'])
        for (i,q),v in sorted(flags.items()):
            pair=pairs[i]['pair']
            gold=[x['gold'][q*3]for x in pair]
            values=[[v.get((typ,j,f),'')for j in (0,1)for f in (0,1)]for typ in ['n','genus','blank','alias']]
            passed=lambda a:all(val in gold[j//2]for j,val in enumerate(a))
            ok=passed(values[0]);double=ok and passed(values[3])if pairs[i]['dual']else None
            wr.writerow([i,q,gold[0]!=gold[1],*[ '/'.join(x[k]or ''for x in pair)for k in ('n','alias')],gold,*[' '.join(a)for a in values],ok,double])
            if double and gold[0]!=gold[1]:both.append(i)
    latin=sels['latin']
    # How often does the branch closer to d restore the candidate vector better?
    abc=trace[-4,start:][latin]
    delta=abc[...,4]-abc[...,5]
    y=z[:,latin]
    errs=np.stack([np.square(center(y[...,q,a:b]-y[:1,...,q,a:b])).sum((2,4))for q,(a,b)in enumerate(limits)],-1)
    actual=errs[4]-errs[2]
    def similarity(a,b):return float(np.corrcoef(a.flatten(),b.flatten())[0,1])
    angle=dict(n=delta.size,G_long=int((delta>0).sum()),G_wins=int((actual>0).sum()),agree=int((delta*actual>0).sum()),
               identity_check=int(((abc[...,0]-abc[...,1])*delta>0).sum()),r=similarity(delta,actual/(errs[1]+1e-10)))
    same=np.array([len(d['rows'][8*(start+i)]['ids'])==len(d['rows'][8*(start+i)+4]['ids'])for i in range(len(ds))])
    extra={}
    for typ,sel in [('length',latin&same),('US',latin&np.array([pairs[v['i']]['site']=='US'for v in ds])),('AU',latin&np.array([pairs[v['i']]['site']=='AU'for v in ds]))]:
        rr=recovery(z,sel);extra[typ]=[rr['n'],*[rr['R'][k]for k in [2,4,8,10]]]
    result=dict(angle=angle,extra=extra,double=both)
    write(p/'diagnostics.json',result)
    print(tag,result)
if __name__=='__main__':
    for t in sys.argv[1:] or MODELS:analyze(t)
