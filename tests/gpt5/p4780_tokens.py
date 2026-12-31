"""Exploratory token attention atlas plus independent row-level checks from archived cases."""
from p4780_stats import *
from collections import defaultdict
def main():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    g=defaultdict(list);ct=read(R/'conclusion.json')
    diag=defaultdict(list)
    with (R/'case_results.jsonl').open(encoding='utf8')as f:
        for i,line in enumerate(f):
            v=json.loads(line)
            if i%256==0:p=np.load(part(i))
            assert i==v['row'] and v['text']==rows[i]['text']
            y=np.array(v['options']);m=y[:,idx[i]]-y[:,idx[i]^1]
            delta(m,p['option'][i%256,:,idx[i]].astype(float)-p['option'][i%256,:,idx[i]^1],1.e-7)
            delta(m,np.array(v['m']),1.e-7)
            assert np.array_equal(np.array(v['top3'])[:,0]==tokens[idx[i]],v['correct'])
            if not v['valid']:continue
            st=style[i];tags=np.array(v['regions'])
            for x in sources[st]:
                k='HDF'.index(x)+1;ids=np.flatnonzero(tags==k).reshape(-1,7)
                for l,toks in enumerate(ids):
                    z=[tk.decode([v['input_ids'][q]]).strip()for q in toks]
                    assert z[4*rank[x][i]]==v['answer'] and z[4*rank[x][i]+2]==['sports','weather'][v['topic']]
                for h in heads:
                    att=p['attention'+h][0,i%256,ids]
                    assert abs(att.sum()-v['mass'][h][k])<1.e-5
                    for t,row in enumerate(att):
                        g[st,x,t,h,rank[x][i]].append(row)
                diag[st,x,rank[x][i]].append(v['up'])
    assert i+1==N
    ar=[]
    for (st,x,t,h,b),items in g.items():
        z=np.array(items).astype(float).mean(0)
        ar.append(dict(style=st,source=x,copy=t+1,head=h,correctRank=b+1,n=len(items),mass=z.sum(),
            code1=z[0],eq1=z[1],topic1=z[2],separator=z[3],code2=z[4],eq2=z[5],topic2=z[6],
            correctCode=z[4*b],otherCode=z[4*(1-b)],correctTopic=z[4*b+2],otherTopic=z[4*(1-b)+2]))
    for st,g0 in ct['groups'].items():
        for x,v in g0['both']['sources'].items():
            delta(np.mean(diag[st,x,1],axis=0)-np.mean(diag[st,x,0],axis=0),np.array([v['up'][k][0]for k in arms]),1.e-7)
    table('tokens.csv',ar);print('Row replay',i+1,'source strata',len(ar))
if __name__=='__main__':main()
