from p4593_heads import heads
from p4593_forecast import forecast
from p4593_trace import trace
from p4593_score import *
def details(d,p):
    doc=jsonread(D/'panel.json')
    train_fam={v['family'] for v in jsonread(D92/'panel.json')['groups']}
    fresh=np.repeat([v['family'] not in train_fam for v in doc['sets']],12)
    cs=np.load(d/'cases.npy')
    lens=np.array([doc['rows'][r]['end']-5 for r in cs[:,0]])
    y=cent(np.load(d/'scores.npz')['y'].reshape(-1,6,6,11).astype(float))
    def name(j):return doc['rows'][j]['text'].splitlines()[2]
    res={}
    for i,(r,c)in enumerate(swaps):
        h=y[:,r][:,:,c][:,3:,3:]
        arm=candidates(y,p,i)
        parts={}
        for label,sel in [('new5',fresh),('seen25',~fresh),('all',lens>0),('covered',lens<=9)]:
            z={k:[float(np.mean((v-h)[sel]**2)),float(np.mean(dc(v-h)[sel]**2)),int(((v.argmax(-1)==h.argmax(-1))[sel]).sum())]for k,v in arm.items()}
            parts[label]=dict(n=int(sel.sum()),models=z)
        res[str(i)]=parts
    with (D/'held.csv').open('w',encoding='utf-8-sig',newline='')as file:
        writer=csv.writer(file)
        writer.writerow(['family','template','recipient','K','V','natural','actual','linear','rank2','form','mseW','mse2'])
        arm=candidates(y,p,0)
        for i,a,c in itertools.product(range(len(cs)),range(3),range(3)):
            row=cs[i];t=y[i,3+a,3+c]
            writer.writerow([doc['sets'][i//12]['family'],i//6%2,name(row[0]),name(row[3+a]),name(row[3+c]),HUES[y[i,0,0].argmax()],HUES[t.argmax()],*[HUES[arm[k][i,a,c].argmax()]for k in ['W','low','form']],*[float(np.mean((arm[k][i,a,c]-t)**2))for k in ['W','low']]])
    save(D/'subsets.json',res)
def main():
    d,p=start(sys.argv[1])
    for f in [table,forecast,heads,trace,details]:
        print(clock(),f.__name__,flush=True)
        if f==heads:heads(d)
        else:f(d,p)
if __name__=='__main__':main()
