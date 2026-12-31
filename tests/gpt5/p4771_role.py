"""Exploratory. Same sequence, position and vocabulary except a one-token query."""
from p4771_panel import *
def prepare():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    doc=read(R/'llama.json')
    rows=[];seq=[];reg=[]
    for slot,k,a,b in bank():
        if slot<8:continue
        w='vehicle' if k==3 else 'country'
        sent=a.replace('_',w)
        for rev in [0,1]:
            for q in ['paper','animal']:
                labels=['country','vehicle','nation','countryside','music','transport',q]
                for mode in ['term','topic']:
                    text='Sentence: '+sent+'\nTerm: '+w+'\nOptions: '+', '.join(labels[::-1 if rev else 1])+'.\nReturn the '+mode+'.\nAnswer:'
                    z=tk.encode(text);idx=doc['cols'][voc.index(w)][0]
                    hits=[j for j,t in enumerate(z.ids)if t==idx]
                    assert len(hits)==3
                    rs=[int(left>=10 and left<10+len(sent))for left,h in z.offsets];rs[hits[2]]=2
                    assert rs[hits[0]]==1 and rs[hits[1]]==0
                    rows.append(dict(text=text,domain=types[k],pair=slot*4+k,rev=rev,rival=q,task=mode,answer=w if mode=='term'else labels[k+2],target=w,source=hits[2],positions=hits))
                    seq.append(z.ids);reg.append(rs)
    assert len(set(map(tuple,seq)))==1024
    for i,x in enumerate(seq):
        for v in [1,2]:
            y=seq[i^v];assert len(x)==len(y) and sum(a!=b for a,b in zip(x,y))==1
    print(len(seq),max(map(len,seq)),rows[0])
    if 'check'in sys.argv:return
    assert not (R/'role_seal.json').exists()
    write(R/'role_input.json',dict(rows=rows,seq=seq,reg=reg))
    fs=[Path(__file__),src/'p4771_replay.py',R/'role_input.json',R/'role_protocol.md',R/'main/lock.json',R/'seal.json']
    write(R/'role_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in fs})
if __name__=='__main__':prepare()
