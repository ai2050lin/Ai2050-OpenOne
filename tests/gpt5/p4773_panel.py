"""P4773. Same lexical endpoint. Source families and replay keys kept explicit."""
from p4772_panel import *
old=R;R=P/'p4773';release=base/'p4773'
G8=[11873,10544];nine=[11873]+read(old/'main/lock.json')['pos']
def panel():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    prev=read(old/'rows.json');pdoc=read(old/'llama.json')
    seq=[];reg=[];rows=[]
    def add(text,task,answer,slot,group,form,source,entity,split):
        x=tk.encode(text)
        if source is not None:
            assert x.ids==pdoc['seq'][source]
            mark=pdoc['reg'][source]
        else:
            mark=[]
            lo=text.index(entity);hi=lo+len(entity)
            for i,(a,b) in enumerate(x.offsets):
                lab=1 if a<lo else 2 if a<hi else 3
                if x.ids[i] in [pdoc['cols'][0][0],pdoc['cols'][2][0]]:lab=4
                mark.append(lab)
            mark[-2]=5;mark[-1]=0
        alt='city'if answer=='country'else 'country'
        if source is not None:alt=prev[source]['right']
        rows.append(dict(row=len(rows),task=task,target=answer,slot=slot,group=group,form=form,source=source,entity=entity,
                         train=split,text=text,left='country',right=alt,answer=prev[source]['answer'] if source is not None else answer))
        reg.append(mark);seq.append(x.ids)
    for tr in [True,False]:
        for slot in (range(16)if tr else range(16,96)):
            for target,items in [('country',countries),('city',cities)]:
                e=items.split()[slot]
                for f in range(2):
                    a=['country','city'][f];b=['city','country'][f]
                    header='Use one word, '+a+' or '+b+'.\n'
                    add(header+f'Place: {e}\nPrinted word: {target}\nRepeat the printed word:', 'copy',target,slot,target,f,None,e,tr)
                    add(header+f'Place: {e}\nGive the geographical category:', 'retrieve',target,slot,target,f,None,e,tr)
                    add([f'I grew up in {e}. It is a beautiful',f'On our trip to {e}, we traveled all over the'][f],'continue',target,slot,target,f,None,e,tr)
                    add([f'Name the type of place.\nAsia: continent\nNile: river\n{e}:',
                         f'Write the basic geographical category.\nPacific: ocean\nEurope: continent\n{e}:'][f],'uncued',target,slot,target,f,None,e,tr)
        for n,r in enumerate(prev):
            if r['train']==tr and r['frame']=='neutral'and r['domain']!='transport':
                add(r['text'],'replay','country',r['slot'],r['domain'],n%16,n,None,tr)
    assert len(set(map(tuple,seq)))==len(rows)==2496 and sum(r['train']for r in rows)==448
    print(len(seq),max(map(len,seq)),rows[448],flush=True)
    check_write(R,5<<30);R.mkdir(exist_ok=False)
    write(R/'rows.json',rows);write(R/'llama.json',dict(model=describe('llama'),seq=seq,reg=reg,cols=pdoc['cols'],words=voc))
    assert describe('llama')==pdoc['model']
    fp=read(old/'verified.json')
    for k,h in fp.items():assert sha(ROOT/k)==h,k
    write(R/'verified.json',fp)
if __name__=='__main__':panel()
