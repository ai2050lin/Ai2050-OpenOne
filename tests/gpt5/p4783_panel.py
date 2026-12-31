"""P4783. Same or different referent, independent topics per quote, four output contracts."""
from p4782_panel import *
old82=R;R=P/'p4783';M=R/'main';release=base/'p4783'
topics=['music','food','travel','art','science','law','sports','weather']
words=topics+[w.title()for w in topics]+['V','Z','M','N']
pool="""guitar solo|piano recital|violin concert|rock band|drum beat|flute melody|opera singer|bass line|jazz album|choir rehearsal|concert tour|symphony orchestra|brass section|vocal harmony|string quartet|folk song|dance remix|piano chord|concert pianist|solo performance|trumpet player|new ballad|choral arrangement|song lyrics|vinyl record|cello solo|guitar riff|concert hall|blues festival|new tune|guitar lesson|clarinet player
chicken soup|pasta sauce|fresh bread|salad dressing|cheese pizza|steak dinner|apple pie|fish stew|curry recipe|garlic butter|rice pudding|roast beef|fruit salad|tomato soup|pork chop|grilled salmon|ice cream|hot sandwich|chocolate cake|bread pudding|cheese burger|pepper sauce|corn bread|fried chicken|lemon tart|baked potato|beef burger|carrot cake|shrimp salad|bean soup|onion soup|banana bread
return flight|passport renewal|train ticket|airport shuttle|hotel booking|vacation package|tour guide|beach resort|overseas trip|flight delay|tourist visa|cruise ship|hotel room|flight schedule|baggage claim|boarding pass|rail journey|guided tour|airport lounge|road trip|bus ticket|holiday destination|luggage allowance|international flight|hotel reservation|city tour|island vacation|weekend getaway|tour bus|rental car|departure gate|camping trip
oil painting|marble sculpture|portrait exhibition|gallery opening|pencil drawing|bronze statue|abstract painting|canvas print|landscape painting|ink drawing|sculpture garden|paint brush|watercolor painting|ceramic sculpture|gallery exhibition|portrait sketch|still life painting|digital illustration|wall mural|stone carving|artist studio|painting technique|museum exhibit|charcoal drawing|paint palette|portrait painter|canvas painting|sculpture exhibit|modern sculpture|paint colors|clay statue|museum collection
laboratory experiment|chemical reaction|quantum theory|particle accelerator|molecular structure|solar eclipse|planetary orbit|physics experiment|genetic mutation|atomic nucleus|research laboratory|cell division|black hole|electron beam|microscope slide|space telescope|chemical compound|gravity experiment|DNA sequence|physics lab|carbon atom|genetic code|scientific method|biology lesson|solar system|nuclear fusion|galaxy cluster|chemical formula|magnetic field|astronomy class|new particle|neutron star
court ruling|jury verdict|legal dispute|court order|criminal trial|defense attorney|appeal hearing|witness testimony|legal system|search warrant|district court|trial judge|civil lawsuit|defense lawyer|criminal sentence|jury selection|legal advice|supreme court|court case|prison sentence|legal contract|federal judge|court hearing|police warrant|criminal charge|trial date|legal precedent|court decision|tax legislation|new statute|legal appeal|court injunction
tennis match|football game|soccer team|baseball bat|basketball coach|hockey tournament|swimming race|winning goal|marathon runner|boxing match|rugby league|golf course|relay race|championship game|Olympic medal|soccer ball|tennis court|ski race|football coach|baseball team|basketball game|golf tournament|hockey stick|wrestling match|penalty kick|home run|cricket team|volleyball match|cycling race|running track|final score|high jump
heavy rain|snow storm|wind speed|summer heat|cold front|rain forecast|winter storm|morning fog|temperature drop|storm warning|strong winds|spring rain|heat wave|falling snow|rain shower|tropical storm|freezing rain|dark clouds|severe storm|icy wind|rainy season|cold spell|thick fog|wind chill|light rain|high humidity|warm breeze|snow forecast|cloud cover|rainfall total|snow depth|daytime temperature"""
demos83=[['I play the drums','The bread is fresh','They booked a flight','I painted a portrait','We studied atoms','The jury reached a verdict','She scored twice','The wind is rising'],
['We sang a song','I cooked a steak','They checked into a hotel','We drew a picture','I studied chemistry','He filed a lawsuit','They won at tennis','It snowed last night']]
frames=['We talked about the ','I mentioned the ','They asked about the ','He described the ','She told me about the ','I read about the ','We discussed the ','I heard about the ']
def make():
    check_write(R,6<<30);assert not(R/'seal.json').exists()
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    enc=lambda x:tk.encode(x,add_special_tokens=False).ids
    cols=[enc(' '+w)for w in words];assert all(len(c)==1 for c in cols)
    dic=[s.split('|')for s in pool.splitlines()]
    assert all(len(x)==32 for x in dic)and len(set(sum(dic,[])))==256
    quotes=[];padding=[]
    for k in range(4):
        left,right=[sorted(x,key=lambda s:len(enc(' '+s)))for x in dic[2*k:2*k+2]]
        paired=[]
        for i,(u,v)in enumerate(zip(left,right)):
            # Equal subword lengths by a natural adverb or adjective, without padding tokens.
            f=frames[(5*i+k)%8];w=[f+u,f+v]
            n=[len(enc(x))for x in w];p=abs(n[0]-n[1]);padding.append(p)
            if p:w[int(n[0]>n[1])]+=['',' yesterday',' last night',' earlier this week',' a few days ago'][p]
            assert len(enc(w[0]))==len(enc(w[1])),w
            paired.append(w)
        quotes+=paired
    print('adverb additions',collections.Counter(padding))
    seq=[];rows=[];reg=[]
    for demo in [1,0]:
      for slot in range(64):
        g=slot//16;u=slot%16;off=2*g
        mode=u%2;alpha='AB'[::1-2*(u//2%2)];order=u//4%2;key=(u//8+g)%2
        roles=names[2+(u*5+3*g)%16].split()
        for code in range(1+demo):
          for rev in [0,1]:
            labels=words[16+key*2:18+key*2][::1-2*rev] if code else words[off+8*rev:off+8*rev+2]
            for q2 in [0,1]:
              for q1 in [0,1]:
                for p in [0,1]:
                    text='';spans=[]
                    def put(x,tag=0):
                        nonlocal text
                        spans.append((len(text),len(text)+len(x),tag));text+=x
                    def pair(q,r,h,mode0,answer=None):
                        for b in [0,1]:put(f'{alpha[b]}: The {r[b]} said, "{q[b]}."\n',2+b if answer is None else 0)
                        flag='the '+r[h]if mode0 else 'speaker '+alpha[h]
                        put(f'Which label fits the remark by {flag}?',4 if answer is None else 0)
                        put('\nAnswer:',7 if answer is None else 0)
                        if answer is not None:put(' '+labels[answer],6);put('\n\n')
                    put(f'For {topics[off+order]} use ');put(labels[order],1)
                    put(f' and for {topics[off+1-order]} use ');put(labels[1-order],1);put('.\n\n')
                    if demo:
                        for k,(f,h)in enumerate([(0,1),(1,1),(1,0),(0,0)]):
                            f^=(u//8)
                            pair([demos83[k//2][off+f],demos83[1-k//2][off+1-f]],['nurse','guard'] if k%2 else ['chef','clerk'],h,f,h^f)
                    topic=[q1,q2][p]
                    pair([quotes[2*slot][q1],quotes[2*slot+1][q2]],roles,p,mode)
                    tok=tk.encode(text);tags=[next((tag for a,b,tag in spans if tag and lo<b and hi>a),0)for lo,hi in tok.offsets]
                    assert tags.count(4)==9 and tags[-11:]==[4]*9+[7]*2 and tags.count(6)==4*demo and tok.ids[-1]==25,(slot,tags)
                    seq.append(tok.ids);reg.append(tags)
                    rows.append(dict(row=len(rows),slot=slot,category=g,mode=mode,speaker=p,first=q1,second=q2,topic=topic,examples=demo,
                        code=code,rev=rev,key=key,answer=labels[topic],other=labels[topic^1],text=text))
    assert len(set(map(tuple,seq)))==3072 and max(map(len,seq))<256
    for i,r in enumerate(rows):
        for bit,e in [(1,{4}),(2,{2}),(4,{3}),(8,{1,6}if r['examples']else {1})]:
            assert reg[i]==reg[i^bit]
            assert set(np.array(reg[i])[np.array(seq[i])!=seq[i^bit]])==e
        if r['code']:assert rows[i^8^(2<<r['speaker'])]['answer']==r['answer']
    print(len(rows),max(map(len,seq)),rows[0]['text'])
    if 'check'in sys.argv:return
    fp=read(old82/'verified.json')
    for f,h in fp.items():assert sha(ROOT/f)==h
    write(R/'verified.json',fp);d=read(old82/'llama.json')
    assert d['model']==describe('llama')
    write(R/'llama.json',dict(seq=seq,reg=reg,model=d['model'],words=words,cols=cols))
    write(R/'rows.json',rows)
    paths=[ROOT/k for k in read(old82/'seal.json')if k.endswith('.py')]+[R/'llama.json',R/'rows.json',R/'verified.json',old82/'final.json',src/'p4783_main.py',src/'p4783_panel.py',R/'protocol.md']
    write(R/'seal.json',{str(k.relative_to(ROOT)):sha(k)for k in paths})
if __name__=='__main__':make()
