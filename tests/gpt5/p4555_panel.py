"""Fixed distractor pairs from P4553. New crosses change the query, never the background inside a trial."""
from p4555_base import *
def strict(v):
    return v['changed']and v['plain']and all(not tri(a.split()[-1])&tri(b.split()[-1])for a,b,c in v['names'])
def layout(bank,recs):
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def ids(v):return tok.encode(v,add_special_tokens=False).ids
    lookup={v['id']:v for v in bank}
    old=docs54()
    allrows=[]
    for i,v in enumerate(recs):
        a,b=[lookup[k]for k in v['subj']];n=v['names']
        v.update(equal=[len(a['tokens'][k])==len(b['tokens'][k])for k in range(3)],sameGenus=a['genus']==b['genus'])
        for reg in [0,1]:
            # fixed list in the other scientific form. For each order 0/1 common, 2/3 scientific.
            r=1-reg
            for j in range(8):
                o=j//4;y=j%2;u=reg if j&2 else 2
                parts=['Plant list\n',n[o][r],'\n',n[o^1][r],'\nTarget plant\n',n[y][u],'\nTypical flower color: "']
                bits=[ids(x)for x in parts];flat=sum(bits,[])
                m=np.cumsum([len(x)for x in bits]).tolist();s=m[4];f=m[5]
                require(ids(''.join(parts))==flat and len(flat)<=64 and f-s>=2 and bits[-2]==lookup[v['subj'][y]]['tokens'][u],'visible')
                row=dict(i=i,reg=reg,j=j,ids=flat,pos=m[:5]+[f-1,f,m[-1]-1])
                if j&2==0 and v['original']>=0:
                    ref=old['pairs'][8*v['original']+4*r+2*o+y]
                    require(flat==ref['ids']and row['pos']==ref['pos'],'common replay')
                allrows.append(row)
            block=allrows[-8:]
            for j,z in enumerate(block):
                require(z['ids'][:z['pos'][4]]==block[j^2]['ids'][:block[j^2]['pos'][4]]==block[j^1]['ids'][:z['pos'][4]],'fixed')
                require(z['ids'][z['pos'][4]:]==block[j^4]['ids'][z['pos'][4]:],'order')
    return allrows
def prepare():
    r=roster53();bank=r['bank']
    ev=[dict(v,original=i,part='main')for i,v in enumerate(docs54()['test'])if strict(v)]
    dev=[dict(v,original=-1,part='dev')for v in r['options']if v['dev']and v['plain']and v['changed']]
    require(len(ev)==109 and sum(v['same']for v in ev)==53 and len(dev)==75 and not set(x['family']for x in ev)&set(x['family']for x in dev),'split')
    # Isolated P4553 scores are used solely to ascertain detectability in a separate cross-genus panel.
    score=np.load(SRC53/'natural/local/field.npz')['alone'][:,:11]
    gold=np.array([r['gold']for r in bank])
    known=(classify(score).reshape(-1,6)==gold[:,None]).all(1)
    valid=[i for i,x in enumerate(bank)if known[i]and not x['dev']]
    assay=[];used=set()
    for i in [k for k in valid if gold[k]!=9]:
        x=bank[i]
        def fit(j):
            y=bank[j]
            return j not in used and y['family']!=x['family']and gold[j]==9 and not set(x['tokens'][2]+y['tokens'][2])&set(sum(x['tokens'][:2]+y['tokens'][:2],[]))
        arr=[j for j in valid if fit(j)]
        if not arr:continue
        j=min(arr,key=lambda j:(sum(abs(len(p)-len(q))for p,q in zip(x['tokens'],bank[j]['tokens'])),j))
        used.add(j)
        h=[bank[t]for t in ([i,j]if len(assay)%2==0 else [j,i])]
        a={s:[v[s]for v in h]for s in ['names','code','gold']}
        a.update(part='assay',original=-1,subj=[v['id']for v in h],same=False,genus=x['genus'],family=x['family'])
        assay.append(a)
    recs=dev+ev+assay
    rows=layout(bank,recs)
    print('groups',meta49(dev),meta49(ev),len(assay),'strict',sum(strict(v)for v in dev),'known eval colors',Counter(int(gold[i])for i in valid),'representative',[(v['code'],v['original'])for v in ev if v['original']in [146,177]],flush=True)
    return dict(recs=recs,rows=rows,idx=[len(dev),len(ev),len(assay)])
def run(d,store):
    a=prepare()
    if store:save(d/'panel.json',a)
    else:require(read(d/'panel.json')==a,'identity')
if __name__=='__main__':
    spec=dict(SPEC,materials='P4553 all plain changed dev and all strict evaluation. Each pair both list orders and both subjects. R0 fixed history list with common/current target, R1 fixed current list with common/history target. Discovery and main split whole families. Separate ascertainment controls: greedy length-matched cross-family white vs nonwhite, both naturally correct 6/6 isolated P4553. These are exposed and confounded; never pool with main or select by outcomes in the new contexts.')
    calc(protocol('panel',spec,['panel']),run)
