"""P4784. Four permutations of one fixed demonstration set in every frame."""
from p4783_panel import *
from p4778_materials import bank as old78
old83=R;R=P/'p4784';M=R/'main';C=R/'causal';release=base/'p4784'
words=topics+[x.title()for x in topics]+['P','T','J','K']
items="""I tuned my guitar before the concert|I added garlic to the soup
The choir sang a beautiful hymn|The chef grilled some salmon
She played a solo on the violin|She baked a loaf of bread
We recorded our first jazz album|We served roast chicken for dinner
The band rehearsed its new song|The pizza had a crispy crust
He composed a sonata for piano|He sliced an onion for the salad
The drummer kept a steady beat|The cake was filled with cream
I practiced scales on my flute|I mixed butter with sugar and flour
The orchestra performed a symphony|The restaurant serves fresh pasta
We learned to sing in harmony|We roasted potatoes with herbs
The pianist played a waltz|The baker made chocolate cookies
She is writing lyrics for a ballad|She cooked rice with vegetables
I heard a trumpet in the chorus|I tasted the spicy curry
He strummed a chord on his banjo|He ordered a bowl of noodles
Our singer hit a high note|Our waiter brought dessert
The cellist performed a concerto|The stew needs a pinch of salt
We packed our bags for the trip|We drew portraits in charcoal
I booked a flight to Rome|I painted a sunset in oils
The tour guide led us through Venice|The sculptor carved a marble statue
The train tickets are in my suitcase|The gallery displayed a new painting
Our cruise stops at three islands|Our sketches were drawn in ink
She booked a room at a hotel|She worked on a watercolor portrait
We need a visa for our vacation|We saw an exhibition of modern sculpture
I lost my passport at the airport|I mixed paint on a wooden palette
He bought a ticket for the ferry|He painted a mural on the wall
My luggage arrived on a later flight|My drawing won a prize at the gallery
They went backpacking across Europe|They made a mosaic from colored tiles
I reserved seats on the night train|I drew a still life with pastels
Our holiday starts with a flight to Spain|Our exhibition features bronze sculptures
She checked in for the international flight|She stretched a canvas for her painting
We visited six countries on our honeymoon|We sketched the model with pencils
The tourists boarded the sightseeing bus|The museum acquired a famous self portrait
We examined cells under a microscope|The judge dismissed the lawsuit
The chemist measured the reaction rate|The jury reached a guilty verdict
I studied the orbit of Mars|I consulted a lawyer before the trial
The physicist calculated the speed of light|The court issued a search warrant
The telescope revealed a distant galaxy|The witness testified under oath
We ran a controlled experiment in the lab|We filed an appeal against the ruling
The biologist studied a genetic mutation|The attorney questioned the witness
Electrons carry a negative charge|The defendant pleaded not guilty
We measured the mass of a proton|The court overturned the conviction
The researchers sequenced the DNA|The new statute prohibits fraud
I calculated the force of gravity|I served on a jury last month
The astronomer observed a solar eclipse|The prosecutor dropped the charges
The molecule contains two hydrogen atoms|The judge sentenced him to prison
She tested a hypothesis in the laboratory|She sued for breach of contract
We analyzed the spectrum of a star|We challenged the court order
They measured the wavelength of light|They passed a bill banning theft
She won the final set at Wimbledon|Thunder rolled across the valley
Our goalkeeper saved a penalty kick|Freezing drizzle fell across the hills
They scored a touchdown in overtime|The forecast calls for heavy snow
I swam the last lap of the race|I heard a storm was coming tonight
The pitcher struck out three batters|The wind blew all afternoon
He took gold in the hurdles|The fog lifted just before sunrise
She scored a basket at the buzzer|A cold front will arrive tomorrow
Our team won the volleyball tournament|The temperature fell below freezing
We played a round of golf on Sunday|We had a shower of rain on Sunday
The basketball referee called a foul|The clouds cleared after the storm
I crossed the finish line in second place|The forecast predicts a sunny weekend
He set a national record in swimming|There was frost on the grass at dawn
The striker scored twice before halftime|A blizzard is expected overnight
The boxer won the title fight|A hurricane is moving toward the coast
Our captain lifted the championship trophy|Strong winds are forecast for tonight
She served an ace on match point|It rained steadily until noon""".splitlines()
demos84=[
['We sang a lullaby','My band played a gig','I played the harp','He wrote a melody'],
['I ate a burger','I baked a pie','We had salad for lunch','She cooked a steak'],
['We flew to Japan','They went on a cruise','I booked a tour','She packed her bags'],
['I painted a picture','He drew a portrait','She made a sculpture','They painted on canvas'],
['We studied physics','The lab tested DNA','Stars emit light','I observed bacteria'],
['The jury voted','The lawyer filed suit','He went on trial','The judge ruled'],
['I kicked a goal','Our team played soccer','We won at baseball','He ran a race'],
['It was raining','The wind was strong','It started to snow','The sky was cloudy']]
def build():
    check_write(R,4<<30);assert not(R/'seal.json').exists()
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    cols=[tk.encode(' '+w,add_special_tokens=False).ids for w in words]
    assert all(len(c)==1 for c in cols)
    lines=set(w for q in items for w in q.split('|'))
    assert len(lines)==128 and not lines.intersection(w for q in old78+bank+material+new+pairs for w in q.split('|'))
    rows=[];seq=[];reg=[]
    def push(text,spans,r):
        tok=tk.encode(text);tags=[next((tag for a,b,tag in spans if tag and lo<b and hi>a),0)for lo,hi in tok.offsets]
        assert tok.ids[-1]==25 and tags[-11:]==[4]*9+[7]*2
        assert tags.count(6)==4*r['examples']and tags.count(1)==2*r['examples']
        seq.append(tok.ids);reg.append(tags);rows.append(dict(row=len(rows),text=text,**r))
    rng=np.random.default_rng(4784)
    for i in range(64):
        u=i%16;g=i//16;off=g*2;mode=u%2;flip=u//2%2
        alpha='AB'[::1-2*(u//4%2)];key=(u//8+g)%2;order=(u//8+u//4+u//2+g)%2
        role=names[2+(5*u+3*g)%16].split()
        quotes=items[i].split('|')[::1-2*flip]
        # Each fixed demonstration asks for one topic. The two items per topic use different speakers.
        starts=int(rng.integers(2));join=int(rng.integers(2))
        perm0=[int(rng.integers(2)),int(rng.integers(2))]
        swap=int(rng.integers(2));choose=(u//2+g)%2
        for pat in range(2):
          patstr=[starts,1-starts,starts,1-starts]if not pat else ([starts,starts,1-starts,1-starts]if not join else [starts,1-starts,1-starts,starts])
          for alt in range(2):
            cnt=[0,0];perm=[]
            for x in patstr:
                perm.append(2*x+(cnt[x]^perm0[x]^int(alt and x==swap)));cnt[x]+=1
            for dual in [0,1]:
              for policy in range(3):
                labels=topics[off:off+2]if policy==0 else words[16+2*key:18+2*key][::1-2*(policy-1)]
                for p in range(2):
                    txt='';sp=[]
                    def put(x,tag=0):
                        nonlocal txt
                        sp.append((len(txt),len(txt)+len(x),tag));txt+=x
                    def ask(q,r,h,md,answer=None):
                        for b in [0,1]:
                            if not dual and answer is None and b!=h:continue
                            put(f'{alpha[b]}: The {r[b]} said, "{q[b]}."\n',2+b if answer is None else 0)
                        ptr='the '+r[h]if md else 'speaker '+alpha[h]
                        put(f'Which label fits the remark by {ptr}?',4 if answer is None else 0)
                        put('\nAnswer:',7 if answer is None else 0)
                        if answer is not None:put(' '+labels[answer],6);put('\n\n')
                    put('For '+topics[off+order]+' use ');put(labels[order],1);put(' and for '+topics[off+1-order]+' use ');put(labels[1-order],1);put('.\n\n')
                    for t0 in perm:
                        target=t0//2;h=t0%2;md=h^target^(u//4%2)
                        q=[demos84[off+(target^h^b)][t0] for b in [0,1]]
                        ask(q,['chef','clerk']if t0 in [0,3]else ['nurse','guard'],h,md,target)
                    ask(quotes,role,p,mode)
                    meta=dict(slot=i,group=g,mode=mode,speaker=p,topic=p^flip,dual=dual,policy=policy,pattern=pat,
                         alt=alt,examples=1,order=order,perm=perm,series=patstr,causal=bool(alt==(choose^pat)),answer=labels[p^flip],other=labels[1^p^flip])
                    push(txt,sp,meta)
                    if dual and policy==0 and not pat and not alt:
                        txt='';sp=[];ask(quotes,role,p,mode)
                        neutral.append((txt,sp,dict(meta,examples=0,causal=False,series=[],perm=[])))
    for t0 in neutral:push(*t0)
    assert len(set(map(tuple,seq)))==len(rows)==3200 and max(map(len,seq))<256
    for i,r in enumerate(rows[:3072]):
        if r['dual']:assert reg[i]==reg[i^1]
        if r['policy']==1:
            assert reg[i]==reg[i+2]
            assert set(np.array(reg[i])[np.array(seq[i])!=seq[i+2]])=={1,6}
            assert r['answer']==rows[(i+2)^1]['answer']
        if r['alt']==0:
            assert r['series']==rows[i+12]['series'] and r['perm']!=rows[i+12]['perm']
            assert len(seq[i])==len(seq[i+12])
    print(len(rows),max(map(len,seq)),rows[6]['text'])
    if 'check'in sys.argv:return
    fp=read(old83/'verified.json')
    for f,h in fp.items():assert sha(ROOT/f)==h
    write(R/'verified.json',fp);d=read(old83/'llama.json')
    assert d['model']==describe('llama')
    write(R/'llama.json',dict(seq=seq,reg=reg,model=d['model'],words=words,cols=cols))
    write(R/'rows.json',rows)
    paths=[ROOT/k for k in read(old83/'seal.json')if k.endswith('.py')]+[R/'llama.json',R/'rows.json',R/'verified.json',old83/'final.json',src/'p4783_compact.py',src/'p4784_main.py',src/'p4784_panel.py',src/'p4784_gate.py',R/'protocol.md']
    write(R/'seal.json',{str(k.relative_to(ROOT)):sha(k)for k in paths})
neutral=[]
if __name__=='__main__':build()
