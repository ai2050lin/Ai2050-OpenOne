"""Read-only trajectory replay for P4789. No GPU and no access to the central registry."""
from p4789_panel import *
from p4789_judge import grade
from p4788_audit import read_down
from scipy.stats import binomtest
import csv,json
atlas=ROOT/'research/gpt5/native_atlas/p4789'
rows=read(R/'panel.json')
def save(path,data):
    with path.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
def counts(xs):return dict(collections.Counter(xs))
def fetch(tag):
    path=R/tag
    for f,h in read(path/'done.json').items():assert sha(path/f)==h,f
    assert read(path/'plan.json')['seal']==sha(R/'seal.json')
    return path,read(R/(tag+'.json')),Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json')),read(path/'outputs.json'),np.load(path/'trace.npz')
def check(tag):
    p,doc,tk,d,tr=fetch(tag)
    expected=design(rows)
    assert len(d)==len(expected)==3056
    assert len(doc['seq'])==2*len(rows)
    for i,v in enumerate(doc['seq']):
        assert tk.encode(rows[i//2]['prompts'][i%2]).ids==v and v[-1]==315
    nat={v['seq']:i for i,v in enumerate(d)if v['arm']=='raw'}
    assert len(nat)==len(doc['seq'])
    g=doc['shared'];c=doc['ctrl']
    w=np.load(old/tag/'lock.npz')
    assert g==[j for j in w['groups'][1]if j in w['old'][1]]
    assert c==[k for j,k in zip(w['groups'][1],w['ctrl'][1])if j in g]
    assert not set(c)&set(g)
    keep=tr['keep'].tolist();zs=tr['z0']
    gaps=[];prod=[];exact=[]
    for step in range(read(p/'audit.json')['steps']):
        z=tr['z'+str(step)]
        prod.append(float(abs(z[0]*z[1]-z[2]).max()))
        a,b=tr['index'+str(step)]
        assert list(a)==[i for i,x in enumerate(d)if len(x['tokens'])>step or step==1]
        if step==0:assert list(b)==[x['seq'] for x in d]
        else:
            keys=[(d[i]['seq'],*d[i]['tokens'][:step])for i in a]
            assert len(set(zip(keys,b)))==len(set(keys))==len(set(b))==z.shape[1]
    assert max(prod)<.03
    down=read_down(tag,keep)
    j=[keep.index(i)for i in g];k=[keep.index(i)for i in c]
    val=zs[2][:,j].astype(float)@down[:,j].T;ctrl=zs[2][:,k].astype(float)@down[:,k].T
    own,scale,delta,cols,scores=[tr[k]for k in ('own','scale','delta','competitors','scores')]
    loc={int(v):j for j,v in enumerate(cols)}
    lines=[]
    for i,(x,y)in enumerate(zip(d,expected)):
        seq=x['seq'];r=rows[x['row']];f=x['form'];arm=x['arm']
        for key in ('row','seq','source','form','arm'):assert x[key]==y[key]
        assert x['text']==tk.decode(x['tokens'],skip_special_tokens=True)
        assert 1<=len(x['tokens'])==len(x['rival'])==len(x['lp'])==len(x['logit'])<=18
        assert x['stop']in ('EOS','boundary','limit') and max(x['lp'])<.001
        if x['stop']=='limit':assert len(x['tokens'])==18
        assert all(l>=u[1]for l,u in zip(x['logit'],x['rival']))
        first=x['tokens'][0];second=x['rival'][0][0]
        gaps.extend([abs(float(scores[i,loc[u]])-log)for u,log in [(first,x['logit'][0]),(second,x['rival'][0][1])]])
        a=val[seq];n=np.linalg.norm(a);src=x['source'];v=ctrl[seq]if arm=='active'else val[src]if src is not None else a
        m=n/np.linalg.norm(v)
        shift={'raw':a*0,'active':-m*v,'off':-a}.get(arm,m*v-a)
        exact.append(max(abs(n-own[i])/(1+n),abs(m-scale[i])/(1+m),abs(np.linalg.norm(shift)-delta[i])/(1+n)))
        if src is not None:
            donor=rows[src//2]
            assert (donor['value']==r['value'])==(arm in ('self','peer'))
            assert (donor['name']==r['name'])==(arm in ('self','flip'))
        else:donor=None
        ref=d[nat[seq]];u=ref['tokens'][0];v=ref['rival'][0][0]
        margin=float(scores[i,loc[u]]-scores[i,loc[v]])
        h,label=grade(r,x)
        basegap=ref['logit'][0]-ref['rival'][0][1]
        lines.append(dict(model=tag,row=x['row'],group=r['group'],case=i,prompt=r['prompts'][f],form=f,arm=arm,name=r['name'],
          reference=r['value'],source=src,sourceName=donor['name'] if donor else '',status=label,clause=h,stop=x['stop'],answer=x['text'],
          top=tk.decode([first]),rival=tk.decode([second]),topLogit=x['logit'][0],rivalLogit=x['rival'][0][1],
          naturalA=tk.decode([u]),naturalB=tk.decode([v]),rawMargin=basegap,pairedMargin=margin,drop=basegap-margin,flip=first!=u,
          changed=ref['text'].strip()!=x['text'].strip(),position=len(doc['seq'][seq])-1,nameLength=len(doc['spans'][seq]),
          own=float(own[i]),scale=float(scale[i]),delta=float(delta[i]),low=basegap<.5))
    assert max(gaps)<.01 and max(exact)<.0001
    # Prior fixed-prefix raw/off/control scoring retained as a separate technical replication.
    br=read(old/'bridge/cases.json');bt=np.load(old/'bridge'/tag/'end.npz')
    trial=[]
    for y in lines:
        if y['group']!='anchor' or y['arm']not in ('raw','off','active'):continue
        ix=[i for i,o in enumerate(br) if o['prompt']==y['prompt']]
        if not ix:continue
        k={'raw':0,'off':4,'active':8}[y['arm']]
        j=ix[0];x=d[y['case']]
        trial.append([y['case'],bool(x['tokens'][0]==bt['ids'][k,j,0]),abs(float(bt['top'][k,j,0])-x['logit'][0])])
    audit=dict(tag=tag,n=len(lines),steps=len(prod),stop=counts(x['stop'] for x in d),maxLogit=max(gaps),maxProduct=max(prod),maxWrite=max(exact),
         bridgeN=len(trial),bridgeChanged=[v for v in trial if not v[1]],bridgeError=max(v[2]for v in trial),raw=sha(p/'done.json'),seal=sha(R/'seal.json'))
    print(audit,flush=True);write(p/'check.json',audit);save(p/'answers.csv',lines)
    with (p/'case_results.jsonl').open('w',encoding='utf8')as output:
        for y,x in zip(lines,d):print(json.dumps({**y,'trace':x},ensure_ascii=False),file=output)
    return lines
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:check(t)
