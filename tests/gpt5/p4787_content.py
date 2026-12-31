"""Post hoc timing: first lexical match to the final judged value of a complete answer."""
from p4787_trace import *
def locate(tk,d,a):
    val,=d['values']
    text=d['text'];words=list(re.finditer(r'[a-z]+',text.lower()))
    end=next(w.end()for w in words if val in hits(text[:w.end()],a))
    start=max(w.start() for w in words if w.start()<end and val in hits(text[w.start():end],a))
    prefix=[tk.decode(d['tokens'][:j+1],skip_special_tokens=True)for j in range(len(d['tokens']))]
    # Match the stable decoded prefix even in the presence of byte fallback.
    lengths=[len(__import__('os').path.commonprefix([x,text])) for x in prefix]
    return next(j for j,n in enumerate(lengths)if n>start),next(j for j,n in enumerate(lengths) if n>=end),text[start:end]
def explore(tag):
    grid=table(output(tag));p=R/tag;tk=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    lock=np.load(p/'lock.npz');tr=np.load(p/'trace.npz')
    idx={v:i for i,v in enumerate(tr['keep'])}
    bystep=collections.defaultdict(list)
    for i in test:
        if not ok(grid,i):continue
        r=rows[i];a=r['task']
        for k in ['first','natural','off','equal','rephrase','same','other']:
            d=grid[i][k]
            if d['label'] not in ['target','alternate']:continue
            t,v,word=locate(tk,d,a)
            bystep[t].append(dict(row=i,task=a,name=r['name'],reference=r['value'],arm=k,case=d['id'],decision=t,endToken=v,
                                    firstMatch=word,label=d['label'],margin=d['logit'][t]-d['rival'][t][1],answer=d['text'].strip()))
    events=[]
    for j in sorted(bystep):
        lut=dict(zip(*tr['index'+str(j)]));z=tr['z'+str(j)]
        for event in bystep[j]:
            a=event['task'];gid=lock['groups'][a]
            q=lut[event['case']]
            signal=z[:,q][:,[idx[u]for u in gid]]
            m=int(np.argmax(abs(signal[2])*lock['norm'][gid]))
            event.update(peakUnit=int(gid[m]),siluGate=signal[0,m],up=signal[1,m],z=signal[2,m],norm=np.linalg.norm(signal[2]))
            events.append(event)
    save(atlas/f'{tag}_content.csv',events)
    out=[]
    e={(m['row'],m['arm']):m for m in events}
    for a in [0,1,2,None]:
        ix=[i for i in test if ok(grid,i) and (a is None or a==rows[i]['task'])]
        def summarise(ids):
            def count(k):
                changes=[i for i in ids if grid[i]['natural']['text'].strip()!=grid[i][k]['text'].strip()]
                return dict(changed=len(changes),kept=sum(grid[i][k]['label']=='target' for i in changes),
                    lost=sum(grid[i][k]['label']=='alternate' for i in changes),undecided=[i for i in changes if (i,k)not in e])
            return dict(n=len(ids),off=count('off'),equal=count('equal'))
        groups=[[i for i in ix if min(2,e[i,'natural']['decision'])==j]for j in range(3)]
        assert sum(map(len,groups))==len(ix)
        out.append(dict(attr=a,n=len(ix),at0=summarise(groups[0]),at1=summarise(groups[1]),later=summarise(groups[2]),
                  both=sum(e[i,'natural']['decision']<2 and e[i,'first']['decision']<2 for i in ix)))
    write(p/'timing.json',out)
    print(tag,[(u['n'],u['at0']['n'],u['at1']['n'],u['later']['n'],u['both'])for u in out])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:explore(tag)
