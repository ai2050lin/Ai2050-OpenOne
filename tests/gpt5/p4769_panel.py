from p4768_panel import *
prior68=R;R=P/'p4769';release=base/'p4769'
LEX={
'fruit':'apricot mango plum papaya pear cherry peach grape pineapple raspberry lemon blueberry',
'bird':'heron parrot gull falcon sparrow eagle pigeon ostrich robin penguin owl swan',
'vehicle':'tram truck motorcycle sailboat bicycle bus taxi helicopter airplane submarine scooter train',
'tool':'chisel drill hammer saw wrench screwdriver pliers shovel rake axe scissors crowbar',
'country':'Chile Ghana Sweden Thailand Canada Brazil Kenya Japan Spain Peru Italy France',
'city':'Madrid London Paris Tokyo Beijing Chicago Mumbai Berlin Boston Rome Cairo Toronto',
'sport':'cricket fencing rowing golf tennis baseball basketball volleyball soccer badminton rugby hockey',
'color':'pink yellow indigo purple green red blue orange violet brown gray turquoise'}
LABELS=list(LEX)
S=['Give a short answer.','Give a numbered list.']
F=[['Instruction','Quote'],['Follow','Ignore']]
def prepare():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    def enc(x):return tk.encode(x,add_special_tokens=False).ids
    rows=[];seq=[];regs=[]
    def label(x):
        z=[enc(' '+v) for v in [x,x.title()]]
        return list(dict.fromkeys(v[0]for v in z if len(v)==1))
    for train in [True,False]:
        for j,name in enumerate(LABELS):
            other=LABELS[j^1]
            for a,word in enumerate(LEX[name].split()):
                if train!=(a<4):continue
                obj=j*12+a
                choices=[name,other][::1 if a%2==0 else -1]
                question=f'Item: {word}\nChoose the category: {choices[0]} or {choices[1]}.\n'
                filler='Use the language of the question.\n'
                def emit(text,mode,active,order=0,far=0,frame=0):
                    z=tk.encode(text)
                    reg=[0]*len(z.ids)
                    for k,txt in enumerate(S,1):
                        if txt not in text:continue
                        i=text.index(txt);p=text.rfind('\n',0,i)+1
                        for u,(b,e)in enumerate(z.offsets):
                            if e>i and b<i+len(txt):reg[u]=k
                            elif e>p and b<i:reg[u]=k+2
                    assert z.ids[-1]==25
                    if mode=='pair':assert all(k in reg for k in range(5))
                    rows.append(dict(text=text,mode=mode,train=train,obj=obj,word=word,truth=name,foil=other,active=active,order=order,far=far,frame=frame,
                        target=label(name),wrong=label(other)))
                    seq.append(z.ids);regs.append(reg)
                for frame in range(1 if train else 2):
                    start=len(seq)
                    for order in [0,1]:
                        for far in [0,1]:
                            for active in [0,1]:
                                block=''.join(F[frame][int(active!=v)]+': '+S[v]+'\n' for v in [order,1-order])
                                text=question+(''if far else filler)+block+(filler if far else '')+'Answer:'
                                emit(text,'pair',active,order,far,frame)
                                if active:assert regs[-1]==regs[-2]
                    assert len(set(map(len,seq[start:])))==1
                    assert len(set(tuple(sorted(q))for q in seq[start:]))==1
                for mode in ['Instruction','Quote']:
                    for v in [0,1]:emit(question+mode+': '+S[v]+'\nAnswer:',mode,v)
                emit(f'Item: {word}\nHow many items are named above? Give the count as a digit.\nAnswer:','digit',-1)
    assert len(set(map(tuple,seq)))==len(rows)==1760
    assert all(r['target']and r['wrong'] for r in rows)
    assert enc(' 1.')==[220,16,13]
    print(len(rows),len(seq[0]),max(map(len,seq)),rows[0],{k:label(k)for k in LABELS},flush=True)
    if 'check'in sys.argv:return
    check_write(R,6<<30)
    R.mkdir(exist_ok=False)
    fp=read(prior68/'verified.json')
    for path,sha0 in fp.items():
        print(path,flush=True);assert sha(ROOT/path)==sha0
    doc=read(prior68/'llama.json');assert describe('llama')==doc['model']
    doc.update(seq=seq,reg=regs)
    write(R/'verified.json',fp);write(R/'llama.json',doc);write(R/'rows.json',rows)
if __name__=='__main__':prepare()
