"""P4777. Topic versus arbitrary next-token key. No new native selection."""
from p4776_panel import *
prev=R;R=P/'p4777';release=base/'p4777';M=R/'main'
pilot="""I sang a Christmas carol|I roasted cauliflower
I composed a new song|I tasted a plum
We recorded the drums|We sliced the ham
The guitarist went on tour|The cook chopped basil
I played Mozart on the piano|I cooked a pot of beans
We sang in the school choir|We toasted two bagels
I booked a jazz concert|I ordered fries
She learned the violin|She peeled a peach""".splitlines()
names="""doctor patient
teacher student
buyer seller
host guest
pilot passenger
parent child
king queen
driver officer
coach player
farmer baker
author reader
judge lawyer
writer editor
manager worker
sister brother
captain soldier
father mother
son daughter""".splitlines()
words=['music','food','X','Y','A','B']
def prompt(style,quotes,nms,letter,pos,mode,mapping,flip):
    cue=lambda a,p,m: 'AB'[p^letter] if not m else a[p]
    ans=['music','food'] if mapping==2 else ['X','Y'][::1-2*mapping]
    key=' | '.join(f'{ans[u]} = {["music","food"][u]}' for u in sorted(range(2),key=lambda u:ans[u]))
    word='Topic' if mapping==2 else 'Code'
    title='Give the topic of the selected quote. Choose music or food.' if mapping==2 else 'Give the code for the topic of the selected quote. '+key+'.'
    def item(who,q,sel,m,demo=False):
        pre=''.join(f'{"AB"[j^letter]}: The {who[j]} said, "{q[j]}."\n'for j in range(2))
        suffix='Selected: '+cue(who,sel,m)+'\n'
        if mapping!=2 and style in [1,3]:suffix+=key+'\n'
        return pre+suffix+word+':'
    demos=[(['nurse','guard'],['We baked bread','I played guitar'],0,0,1),(['chef','clerk'],['He sang a song','We ate cheese'],0,1,0),
           (['chef','clerk'],['I cooked a meal','I played drums'],1,0,0),(['nurse','guard'],['We sang a duet','I ate an egg'],1,1,1)]
    if style in [0,1]:demos[1]=(['chef','clerk'],['I ate cheese','He sang a song'],1,1,0)
    intro=title+'\n\n'+''.join(item(w,q,p,m)+' '+ans[y]+'\n\n' for w,q,p,m,y in demos[:2 if style<2 else 4])
    return intro+item(nms,quotes[::1-2*flip],pos,mode),ans[pos^flip]
def make(held=False):
    if held:
        from p4777_materials import bank
        styles=[read(R/'choice.json')['style']]
    else:bank=pilot;styles=range(4)
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    T=lambda w:tk.encode(' '+w,add_special_tokens=False).ids
    assert all(len(T(w))==1 for w in words)
    rows=[];seq=[]
    for style in styles:
      for i,line in enumerate(bank):
        quotes=line.split('|');who=names[2+i%16 if held else i%2].split()
        if i//16%2:who.reverse()
        for mapping in range(3):
          for flip in range(2):
            for mode in range(2):
              for pos in range(2):
                txt,ans=prompt(style,quotes,who,(i//32+i)%2,pos,mode,mapping,flip)
                ids=tk.encode(txt).ids;assert ids[-1]==25
                rows.append(dict(row=len(rows),slot=i,rolepair=i%16,style=style,mapping=mapping,flip=flip,mode=mode,pos=pos,topic=pos^flip,answer=ans,cue=txt.split('Selected: ')[-1].splitlines()[0],text=txt))
                seq.append(ids)
    for i,x in enumerate(seq):
        assert len(x)==len(seq[i^1]),rows[i]['cue']
        if i%24<16:assert len(x)==len(seq[i//24*24+(i%24^8)])
    print(len(rows),max(map(len,seq)),rows[0])
    dest=R if held else R/'pilot'
    check_write(R,6<<30);dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'seal.json').exists()
    fp=read(prev/'verified.json')
    if not held:
        for f,h in fp.items():assert sha(ROOT/f)==h
        write(R/'verified.json',fp)
    doc=read(prev/'llama.json');assert describe('llama')==doc['model']
    write(dest/'rows.json',rows);write(dest/'llama.json',dict(seq=seq,reg=[[0]*len(x) for x in seq],cols=[T(w)for w in words],words=words,model=doc['model']))
    fs=[ROOT/f for f in read(prev/'seal.json')if f.endswith('.py')]+[dest/'llama.json',dest/'rows.json',R/'verified.json',prev/'main/lock.json',prev/'final.json',src/'p4777_panel.py',src/'p4777_cal.py',dest/'protocol.md']
    if held:fs+=[src/'p4777_main.py',src/'p4777_materials.py',R/'choice.json',R/'pilot/main/done.json']
    write(dest/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
if __name__=='__main__':make('held' in sys.argv)
