"""Same history bag, same question. Only the placements of four example labels change."""
from p4771_panel import *
prior71=R;R=P/'p4772';release=base/'p4772'
voc=voc+['tool','fruit','food','sport']
tools="""hammer saw screwdriver wrench drill chisel pliers axe shovel rake file crowbar scissors spanner mallet pickaxe vise hacksaw hoe trowel awl clamp sander hatchet scalpel pitchfork level sickle scraper corkscrew shears jack blowtorch planer caliper knife chainsaw stapler tweezers brush""".split()
fruits="""apple pear peach plum lemon banana strawberry melon grape mango orange apricot cherry kiwi raspberry blueberry blackberry lime pineapple papaya watermelon nectarine fig pomegranate guava tangerine grapefruit lychee cantaloupe cranberry passionfruit persimmon mulberry mandarin quince dragonfruit durian gooseberry starfruit kumquat""".split()
def prepare():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    cols=[tk.encode(' '+k,add_special_tokens=False).ids for k in voc]
    assert all(len(x)==1 for x in cols)
    rows=[];seq=[];reg=[]
    def emit(text,slot,domain,left,right,side,frame,order,query,span,focus):
        v=tk.encode(text); tokens=v.ids;assert tokens[-1]==25
        lo=text.rindex(span)
        mark=[1 if a<lo else 2 if a<lo+len(span)else 3 for a,b in v.offsets]
        if focus is not None:
            h=max(i for i,n in enumerate(tokens)if n==cols[voc.index(focus)][0]);mark[h]=4
        mark[-2]=5;mark[-1]=0
        reg.append(mark);seq.append(tokens)
        rows.append(dict(slot=slot,domain=domain,frame=frame,order=order,query=query,side=side,answer=[left,right][side],left=left,right=right,text=text,train=slot<8))
    for slot,k,a,_ in bank():
        w='vehicle'if k==3 else 'country'
        sent=a.replace('_',w);topic=types[k] if k>1 else ['nation','countryside'][k]
        for frame,keys in [('neutral',['A','B']),('literal',['Term','Topic'])]:
            for order in [0,1]:
                for key in [0,1]:
                    for side in [0,1]:
                        flip=key^side
                        stem='Choose the topic from nation, countryside, music, transport, food or sport.\n\n'
                        for line,term,cat in [('He baked bread.','bread','food'),('We play tennis.','tennis','sport')]:
                            stem+=f'Sentence: {line}\nFocus: {term}\n'
                            for f in [order,1-order]:stem+=keys[f]+': '+[term,cat][f^flip]+'\n'
                            stem+='\n'
                        text=stem+'Sentence: '+sent+'\nFocus: '+w+'\n'+keys[key]+':'
                        emit(text,slot,types[k],w,topic,side,frame,order,key,sent,w)
        if k!=3:continue
        words=dict(vehicle=cars.split()[slot],animal=animal.split()[slot],tool=tools[slot],fruit=fruits[slot])
        for lhs,rhs in [('vehicle','animal'),('vehicle','tool'),('vehicle','fruit'),('animal','fruit')]:
            for order in [0,1]:
                for side in [0,1]:
                    name=words[[lhs,rhs][side]]
                    labels=' or '.join([lhs,rhs][::-1 if order else 1])
                    sent='The '+name+' is a type of _.'
                    text='Fill in the blank with one word.\nSentence: A rose is a _.\nAnswer: flower\nSentence: A robin is a _.\nAnswer: bird\nOptions: '+labels+'.\nSentence: '+sent+'\nAnswer:'
                    emit(text,slot,lhs+'_'+rhs,lhs,rhs,side,'category',order,0,sent,lhs)
    assert len(seq)==len(set(map(tuple,seq)))==3200
    for i,r in enumerate(rows):
        if r['frame']=='category':continue
        assert sorted(seq[i])==sorted(seq[i^1]) and seq[i][-2:]==seq[i^1][-2:]
        assert len(seq[i])==len(seq[i^1])==len(seq[i^2])
        assert sum(a!=b for a,b in zip(seq[i],seq[i^1]))==4
        assert sum(a!=b for a,b in zip(seq[i],seq[i^3]))==1
    print(len(rows),max(map(len,seq)),rows[640],rows[641],flush=True)
    if 'check'in sys.argv:return
    check_write(R,6<<30);R.mkdir(exist_ok=False)
    fp=read(prior71/'verified.json')
    for k,h in fp.items():assert sha(ROOT/k)==h
    model=read(prior71/'llama.json')['model'];assert model==describe('llama')
    write(R/'verified.json',fp);write(R/'rows.json',rows)
    write(R/'llama.json',dict(model=model,seq=seq,reg=reg,cols=cols,words=voc))
if __name__=='__main__':prepare()
