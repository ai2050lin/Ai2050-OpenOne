"""Fixed equal-length semantic competitor and distance panel, grouped by quotation pair."""
from p4784_panel import *
old=R;R=P/'p4785';M=R/'main';C=R/'causal';release=base/'p4785'
lock=P/'p4776/main/lock.json'
units=sum(read(lock)['18']['M'],[])
assert units[0]==10857 and units[8]==2496 and len(set(units))==16
phrases="""guitar lesson|piano duet|violin player|opera performance|rock concert|drum solo|flute recital|bass guitar|choir practice|symphony concert|folk festival|string orchestra|brass band|jazz concert|cello recital|harp solo|melody of a song|trumpet solo|gospel choir|saxophone solo|choral concert|piano concerto|lyrics of a song|concert pianist|musical score|recording of the song|new album|guitar chords|banjo player|classical symphony|band rehearsal|pop song
bowl of rice|banana cake|cheese sandwich|roast turkey|chicken salad|plate of pasta|vegetable stew|fried egg|baked beans|tomato salad|onion soup|apple tart|butter cookies|bowl of noodles|roast potatoes|grilled steak|fruit pie|lemon pudding|baked fish|beef curry|potato salad|rice pudding|vegetable soup|seafood pizza|chocolate cookies|hamburger|roast lamb|garlic bread|cheese pizza|fresh pastry|carrot soup|bowl of cereal
trip abroad|flight to Paris|cruise to Alaska|tour of Spain|beach holiday|train to London|hotel in Rome|trip to Japan|family vacation|flight to Berlin|bus to Madrid|tourist visa|weekend trip|return journey|hotel reservation|flight to Sydney|trip to France|cruise ship|travel guide|tour bus|summer vacation|tour of Italy|booking for a flight|train ticket|airport terminal|beach resort|visit to Brazil|road trip|trip to Prague|guided tour|boarding pass|journey to China
portrait in oil|landscape painting|marble statue|bronze sculpture|pencil sketch|abstract painting|portrait on canvas|sculpture exhibition|watercolor portrait|mural on the wall|gallery of paintings|canvas painting|oil portrait|charcoal drawing|still life painting|art museum|ceramic sculpture|painting of a river|bronze statue|painted portrait|acrylic painting|modern sculpture|painted mural|stone carving|ink drawing|portrait of a woman|clay statue|abstract sculpture|oil painting|sketch of a tree|sculpture of a man|gallery exhibition
laboratory experiment|chemistry lab|physics experiment|structure of DNA|theory of gravity|study of atoms|planetary orbit|biology textbook|chemical reaction|laboratory microscope|solar system|study of cells|space telescope|astronomy lecture|physics lab|particle accelerator|atomic nucleus|molecular structure|DNA molecule|research laboratory|theory of evolution|behavior of electrons|orbit of Mars|physics textbook|chemical formula|study of galaxies|laboratory results|laws of motion|biology experiment|study of bacteria|structure of proteins|research experiment
court hearing|criminal trial|defense attorney|jury decision|court ruling|legal appeal|judge's verdict|trial lawyer|court order|prison sentence|legal dispute|jury verdict|criminal charge|court case|courtroom testimony|legal contract|appeal hearing|trial judge|witness testimony|court judgment|jury selection|criminal prosecution|legal advice|lawyer's argument|legal case|court decision|court summons|legal complaint|guilty verdict|court of appeal|federal lawsuit|legal system
tennis tournament|football match|baseball game|basketball team|golf championship|soccer match|hockey game|running race|cricket match|cycling race|swimming race|football coach|soccer team|tennis player|basketball game|baseball team|boxing match|hockey team|marathon runner|rugby match|golf tournament|soccer goal|tennis match|football stadium|basketball coach|baseball coach|volleyball team|chess tournament|baseball player|football team|basketball tournament|Olympic race
rain storm|heavy snowfall|strong winds|summer heat|morning fog|cold front|weather forecast|violent thunderstorm|afternoon rain|winter storm|bright sunshine|rain showers|cold weather|storm clouds|icy wind|thick fog|heat wave|tropical storm|heavy rain|snow storm|low temperature|cloudy sky|strong wind|severe drought|hail storm|light rain|freezing rain|sunny weather|wind speed|dense fog|rain forecast|blizzard""".splitlines()
neutral=['wooden desk','old chair','green door','small box','large table','office window','wooden shelf','blue notebook','brown envelope','little wooden box','old wooden table','door to the office','key to the cabinet','handle of the door','small box on the desk','long table in the room','picture frame on the shelf','bag on the floor','keys on the table','plain white wall','front door','empty room','chair','desk','box','table','door','window']
def build():
    assert not(R/'seal.json').exists()
    check_write(R,4<<30);rng=np.random.default_rng(4785)
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    enc=lambda x:tk.encode(x,add_special_tokens=False).ids
    cols=[enc(' '+w)for w in words];assert all(len(c)==1 for c in cols)
    lists=[v.split('|')for v in phrases];assert all(len(v)==len(set(v))==32 for v in lists)
    rows=[];seq=[];reg=[]
    for i in range(128):
        g,u=divmod(i,32);o=2*g;flip=(u//2)%2;md=u%2
        alpha='AB'[::1-2*(u//4%2)]
        role=names[2+(u*3+g*5)%16].split()
        stem=['I mentioned the ','They discussed the ','She described the ','We talked about the '][(u//8+g)%4]
        q=[stem+lists[o+(b^flip)][u]for b in [0,1]]
        distract=[]
        for v in q:
            ok=[stem+w for w in neutral if len(enc(' "'+stem+w+'."'))==len(enc(' "'+v+'."'))]
            assert ok,v
            distract.append(str(rng.choice(ok)))
        key=(g+u//8)%2
        for schedule in range(2):
            pattern=[[0,1,1,0],[1,0,0,1]][schedule]
            if u>=16:pattern=[[1,1,0,0],[0,0,1,1]][schedule]
            seen=[0,0];perm=[]
            for p in pattern:
                perm.append(2*p+(seen[p]^(u//8%2)));seen[p]+=1
            for cond in range(3):
                for pol in range(3):
                    labels=topics[o:o+2]if pol==0 else words[16+2*key:18+2*key][::1-2*(pol-1)]
                    for target in [0,1]:
                        txt='';sp=[]
                        def put(x,k=0):
                            nonlocal txt
                            sp.append((len(txt),len(txt)+len(x),k));txt+=x
                        for l,b in enumerate([u//8%2,1-u//8%2]):
                            put(('For 'if not l else ' and for ')+topics[o+b]+' use ');put(labels[b],1)
                        put('.\n\n')
                        for h in perm:
                            y,j=divmod(h,2);rr=['chef','clerk']if h in [0,3]else ['nurse','guard']
                            for b in range(2):put(f'{alpha[b]}: The {rr[b]} said, "{demos84[o+(y^j^b)][h]}."\n')
                            ptr='the '+rr[j]if j^y^(u//4%2)else 'speaker '+alpha[j]
                            put(f'Which label fits the remark by {ptr}?\nAnswer:');put(' '+labels[y],6);put('\n\n')
                        for b in ([1,0]if cond==2 else [0,1]):
                            v=q[b]if b==target or cond==0 else distract[b]
                            put(f'{alpha[b]}: The {role[b]} said, "{v}."\n',2+b)
                        ptr='the '+role[target]if md else 'speaker '+alpha[target]
                        put(f'Which label fits the remark by {ptr}?',4);put('\nAnswer:',7)
                        e=tk.encode(txt);tags=[next((k for a,z,k in sp if k and x<z and y>a),0)for x,y in e.offsets]
                        assert tags[-11:]==[4]*9+[7]*2 and e.ids[-1]==25 and tags.count(6)==4 and tags.count(1)==2
                        seq.append(e.ids);reg.append(tags)
                        rows.append(dict(row=len(rows),slot=i,group=g,mode=md,policy=pol,speaker=target,condition=cond,schedule=schedule,
                            topic=target^flip,series=pattern,perm=perm,text=txt,answer=labels[target^flip],other=labels[1^target^flip]))
    assert len(set(map(tuple,seq)))==len(rows)==4608
    for i,r in enumerate(rows):
        k=i%18
        if k<6:
            assert reg[i]==reg[i+6]and len(seq[i])==len(seq[i+12])
            assert {reg[i][j] for j,(a,b)in enumerate(zip(seq[i],seq[i+6]))if a!=b}=={3-r['speaker']}
        if r['policy']==1:
            assert reg[i]==reg[i+2] and {reg[i][j]for j,(a,b)in enumerate(zip(seq[i],seq[i+2]))if a!=b}=={1,6}
        if not r['schedule']:assert len(seq[i])==len(seq[i+18])
    print(len(seq),max(map(len,seq)),len(set(tuple(s[:128])for s in seq)),units)
    if 'check'in sys.argv:return
    for f,h in read(old/'final.json')['sha256'].items():assert sha(ROOT/f)==h
    d=read(old/'llama.json');assert d['model']==describe('llama')
    write(R/'llama.json',dict(seq=seq,reg=reg,model=d['model'],cols=cols,units=units))
    write(R/'rows.json',rows)
    paths=[ROOT/k for k in read(old/'seal.json')if k.endswith('.py')]+[R/'llama.json',R/'rows.json',old/'final.json',lock,src/'p4784_panel.py',src/'p4785_panel.py',src/'p4785_main.py',R/'protocol.md']
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in paths})
if __name__=='__main__':build()
