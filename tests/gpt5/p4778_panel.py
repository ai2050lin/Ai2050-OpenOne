"""P4778. New demonstrations; one fully crossed 16-cell block per sentence pair."""
from p4777_panel import *
old77=R;R=P/'p4778';M=R/'main';C=R/'pilot';release=base/'p4778'
codes=['PQ','LR','CD']
words=list('PQLRCDXY')
sample="""The striker scored twice today|We saw lightning in the west
We played a basketball match|A rainstorm flooded the street
I ran a five mile race|Fog covered the valley
We went to soccer practice|A blizzard hit the city
Our team won the baseball game|The sky was sunny all morning
She trained for a swimming race|It rained yesterday
They played hockey yesterday|The wind blew from the north
I served an ace in tennis|The snow melted at noon""".splitlines()
def make(held):
    if held:
        from p4778_materials import bank
        choices=[read(R/'choice.json')['key']]
    else:bank=sample;choices=codes
    rows=[];seq=[];tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    T=lambda w:tk.encode(' '+w,add_special_tokens=False).ids
    assert all(len(T(w))==1 for w in words+['weather','sports'])
    for key in choices:
      for i,pair in enumerate(bank):
        q=pair.split('|');who=names[2+i%16 if held else i%2].split()
        if (i//16)%2:who.reverse()
        alpha='AB'[::1-2*((i//32+i)%2)]
        for m in range(2):
            code=key[::1-2*m];table=f'{code[m]} = {["sports","weather"][m]} | {code[1-m]} = {["weather","sports"][m]}'
            def part(u,v,p,h):
                cue=u[p] if h else alpha[p]
                return ''.join(f'{alpha[j]}: The {u[j]} said, "{v[j]}."\n'for j in range(2))+f'Selected: {cue}\n{table}\nCode:'
            intro='Give the code for the topic of the selected quote. '+table+'.\n\n'
            demos=[(['nurse','guard'],['Snow fell overnight','We played tennis'],0,0,1),
              (['chef','clerk'],['We won the soccer game','Rain fell all day'],0,1,0),
              (['chef','clerk'],['It was foggy','I played baseball'],1,0,0),
              (['nurse','guard'],['I ran a marathon','A thunderstorm is coming'],1,1,1)]
            intro+=''.join(part(u,v,p,h)+' '+code[y]+'\n\n'for u,v,p,h,y in demos)
            for flip in range(2):
              for h in range(2):
                for p in range(2):
                    txt=intro+part(who,q[::1-2*flip],p,h);y=code[p^flip]
                    rows.append(dict(row=len(rows),panel='new' if held else 'pilot',key=key,slot=i,rolepair=i%16,mapping=m,flip=flip,mode=h,pos=p,topic=p^flip,answer=y,text=txt))
    if held:
        # Replicate the expansion on all old trials requiring an output code, no post-selection.
        for r in read(old77/'rows.json'):
            if r['mapping']<2:rows.append(dict(r,panel='old',key='XY',parent=r['row'],row=len(rows)))
    for r in rows:
        ids=tk.encode(r['text']).ids
        assert ids[-1]==25 and len(ids)<256
        seq.append(ids)
    assert len(set(map(tuple,seq)))==len(seq)
    assert all(len(set(map(len,seq[h:h+16])))==1 for h in range(0,len(seq),16))
    dest=R if held else C;check_write(R,6<<30);dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'seal.json').exists()
    print(len(rows),max(map(len,seq)),rows[0],flush=True)
    if not held:
        fp=read(old77/'verified.json')
        for f,h in fp.items():assert sha(ROOT/f)==h
        write(R/'verified.json',fp)
    doc=read(old77/'llama.json');assert describe('llama')==doc['model']
    write(dest/'llama.json',dict(seq=seq,reg=[[0]*len(s)for s in seq],model=doc['model'],words=words,cols=[T(w)for w in words]))
    write(dest/'rows.json',rows)
    paths=[ROOT/k for k in read(old77/'seal.json') if k.endswith('.py')]+[dest/'llama.json',dest/'rows.json',R/'verified.json',prev/'main/lock.json',old77/'final.json',src/'p4778_panel.py',src/'p4778_cal.py',dest/'protocol.md']
    if held:paths+=[src/'p4778_main.py',src/'p4778_materials.py',R/'choice.json',C/'main/done.json']
    write(dest/'seal.json',{str(k.relative_to(ROOT)):sha(k)for k in paths})
if __name__=='__main__':make('held'in sys.argv)
