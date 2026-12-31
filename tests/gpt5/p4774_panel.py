"""Human-authored English contrasts. No occurrence of music in the main clauses."""
from p4773_panel import *
old73=R;R=P/'p4774';release=base/'p4774'
units=read(old73/'main/lock.json')['units']
anchor=[7212,11873,10544];control=[3575,3359,6090]
words=['country','rock','music','nation','stone','art','paper','song','songs','genre','sound','sports','land','nature','radio','earth']
# Each pair is one semantic cluster. The first 16 country pairs are discovery only.
C="""The fiddle player switched to country|A passport identifies a country
The singer performed country|The president governs the country
The band mostly plays country|The embassy represents the country
The songwriter specializes in country|The army defends the country
The festival featured country|The flag represents the country
The DJ put on country|The prime minister leads the country
The radio host prefers country|A border surrounds the country
The guitarist learned country|The diplomat serves the country
The drummer grew up playing country|The constitution governs the country
The choir rehearsed country|The monarch rules the country
The record producer discovered country|The census covers the country
The concert opened with country|The parliament serves the country
The playlist begins with country|The treaty recognizes the country
The vocalist sings country|The ambassador left the country
The dance hall offered country|The map outlines the country
The listeners requested country|The airline serves the country
Our banjo instructor loves country|Portugal is a sovereign country
The pianist improvised some country|Japan is an island country
Her debut album blends pop and country|The refugees fled their home country
The violinist played a medley of country|The travelers entered a foreign country
Several Nashville stars recorded country|The capital lies in the north of the country
The jukebox was playing country|The government runs the country
The bass player toured with a country act|The election was held across the country
The new single sounds like country|Each athlete represented a different country
His acoustic set ended with country|The king returned to his country
The dancers moved to country|The citizens voted to rebuild their country
The harmonica solo was pure country|The national anthem honors the country
The steel guitar gives it a country sound|The ministry issued visas to enter the country
The talent show winner chose country|The postal system spans the entire country
The bluegrass duo recorded a country hit|A national holiday united the country
The live broadcast included country|The new law applies throughout the country
The arranger added a touch of country|Customs officers checked everyone entering the country
The melody has a classic country feel|The trade agreement benefited the country
The opening act played traditional country|The nation declared itself an independent country
Fans sang along to classic country|The invaders withdrew from the country
The backing track was pure country|The delegation arrived in the host country
The new chart ranks the best in country|The head of state addressed the country
The studio session focused on country|The news spread to every province of the country
The sound engineer mixed a country track|A single currency circulates throughout the country
The lyrics sound like vintage country|The consulate helps citizens outside the country
The soundtrack features old country hits|Students learned the name of each country
The award went to a rising country star|The relief agency sent aid to the country
The chorus borrowed a country rhythm|An independence referendum divided the country
The encore was a country ballad|The national team returned to the country
The duet had a country flavor|Our allies recognized the new country
The orchestra performed a country classic|The legislation protects every resident of the country
The baritone recorded a country tune|The constitution defines the borders of the country
The western swing ensemble also plays country|The Olympic delegation marched behind the flag of its country
Two sisters harmonized on a country song|The revolution changed the government of the country
The talent scout signed a country artist|The delegation spoke on behalf of the country
The crowd demanded another country number|The customs union admitted another country
Her first tour was with a country trio|A national emergency was declared in the country
The string quartet tried a country arrangement|The tax code covers every region of the country
The dance floor filled during the country set|New citizens swore allegiance to the country
The acoustic cover became a country favorite|The election observers visited the entire country
A record label promoted a country duo|The international court ruled in favor of the country
He strummed a country chord progression|The constitution lists the official languages of the country
She sang in a country style|The president announced reforms for the country
His first recording was a country waltz|The new republic became a member country
The talent contest had a country category|The peacekeepers left the war-torn country
The background vocals gave it a country twist|The navy protects the coast of the country
The piano bar hosts a country night|Each delegate introduced their country
The tribute album honors a country legend|The legislature passed a budget for the country
The show concluded with a country anthem|The treaty restored sovereignty to the country"""
K="""The amplifier blasted hard rock|A glacier exposed the rock
He tapped a beat to classic rock|The mason split the rock
The power chords defined early rock|A fossil was trapped in the rock
The mosh pit erupted during the rock set|A climber gripped the rock
They plugged in for a night of rock|The volcano spewed molten rock
The club booked a local rock band|The sculptor carved a solid rock
The lead guitarist plays heavy rock|The chisel chipped the rock
The speakers pumped out psychedelic rock|The quarry supplied crushed rock
The stadium filled with rock fans|A diamond drill penetrated the rock
The garage bands kept rock alive|The river eroded the rock
The drummer launched into a rock rhythm|The miner extracted copper from the rock
Loud riffs filled the rock arena|The creek flowed over smooth rock
The radio station streams progressive rock|The geologist collected a sample of rock
Her headphones were blasting rock|The landslide buried the trail in rock
The headliner performed alternative rock|Water seeped through cracks in the rock
The electric guitars gave it a rock edge|A hammer shattered the rock
The festival celebrates indie rock|Magma cools to form solid rock
The stereo was tuned to soft rock|A boulder is a large piece of rock
The encore included three rock anthems|The drill bit struck hard rock
The tribute band played old rock hits|A lizard rested on a warm rock
A distorted guitar is common in rock|The excavation revealed layers of rock
The lead singer fronts a rock group|Waves pounded the coastal rock
The basement club showcases punk rock|The tunnel cuts through bedrock and loose rock
They danced to vintage rock|The quarry workers blasted the rock
The album fuses blues and rock|The cave walls consist of limestone rock
A crowd gathered for the rock concert|The builder used a chunk of rock
His guitar solo sounded like southern rock|The child threw a small rock
The lyrics tell the story of a rock star|The tide uncovered a sharp rock
The bassist taught a class on rock|The mountain is made of volcanic rock
The show features a famous rock quartet|The survey team inspected fractured rock
A live recording captured the energy of rock|The wall was built from slabs of rock
They performed a rock opera|The road crew removed a fallen rock
Her vinyl collection is mostly rock|The specimen is a sedimentary rock
The opening riff is a staple of rock|The avalanche exposed bare rock
Two new rock albums topped the charts|The scientists measured the density of the rock
He played a fast rock instrumental|The rock contained tiny quartz crystals
The arena shook with loud rock|A stream polished the surface of the rock
The group released a rock single|A pickaxe loosened a piece of rock
The keyboard adds a symphonic rock sound|Wind carved the desert rock
Thousands came to hear live rock|The cliff is a mass of granite rock
A dance remix sampled a rock classic|The shovel hit a buried rock
The label reissued an early rock record|The paleontologist broke open the rock
The studio audience cheered the rock act|The climbers tied a rope around the rock
The microphone picked up a rock chorus|A landslide sent a rock downhill
The songs reflect his passion for rock|The bridge rests on solid rock
A musicologist traced the origins of rock|The archaeologist examined the carved rock
The club hired a rock drummer|The waterfall splashed against a rock
The final track is pure rock|The path was blocked by a huge rock""".replace('A musicologist','A historian')
def material():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    cols=[tk.encode(' '+k,add_special_tokens=False).ids for k in words]
    assert all(len(v)==1 for v in cols)
    rows=[];seq=[];reg=[]
    def emit(focus,slot,train,mode,clause,s,w,o,q):
        topic='music'if s else 'nation'if focus=='country'else 'stone'
        hd='Possible topics include nation, stone, '+['art','music'][o]+', food and sport.\n'
        examples='\nSentence: He baked bread.\nFocus: bread\nWord: bread\nTopic: food\n\nSentence: We play tennis.\nFocus: tennis\nWord: tennis\nTopic: sport\n\nSentence: '
        note=' (tag: '+['paper','music'][w]+')' if mode=='tag' else ''
        tail='\nFocus: '+focus+'\n'+['Word','Topic'][q]+':'
        text=hd+examples+clause+note+tail
        x=tk.encode(text);lo=len(hd+examples);hi=lo+len(clause);end=hi+len(note)
        label=[]
        for i,(a,b) in enumerate(x.offsets):
            # final colon, header, demonstration, scene, tag or controlled noun, query
            h=1 if a<len(hd)else 2 if a<lo else 3 if a<hi else 4 if a<end else 5
            if mode=='near' and lo<=a<hi and x.ids[i] in [4731,cols[8][0]]:h=4
            label.append(h)
        label[-1]=0
        assert x.ids[-1]==25 and x.ids.count(4731)==w+o and x.ids.count(cols[words.index(focus)][0])>=2,(clause,x.tokens)
        seq.append(x.ids);reg.append(label)
        rows.append(dict(row=len(rows),family=focus,slot=slot,train=train,mode=mode,clause=clause,semantic=s,word=w,option=o,task=q,
                         answer=topic if q else focus,text=text))
    assert len(C.splitlines())==64 and len(K.splitlines())==48
    for focus,items in [('country',C),('rock',K)]:
        for slot,pair in enumerate(items.splitlines()):
            for s,clause in enumerate(pair.split('|')[::-1]):
                for w in range(2):
                    for o in range(2):
                        for q in range(2):emit(focus,slot,focus=='country'and slot<16,'tag',clause+'.',s,w,o,q)
    for focus,items in [('country',C.splitlines()[16:]),('rock',K.splitlines())]:
        for slot,pair in enumerate(items):
            cue=pair.split('|')[0]
            for w in range(2):
                clause=cue+'. They heard '+focus+' '+['songs','music'][w]+'.'
                for o in range(2):
                    for q in range(2):emit(focus,slot+16*(focus=='country'),False,'near',clause,1,w,o,q)
    assert len(seq)==len(set(map(tuple,seq)))==2560
    for i,v in enumerate(seq):
        for shift in (1,2,4):
            a=seq[i^shift];assert len(a)==len(v)and sum(h!=k for h,k in zip(a,v))==1,(i,shift,v,a)
    print(len(rows),max(map(len,seq)),rows[264],flush=True)
    if 'check'in sys.argv:return
    check_write(R,6<<30);R.mkdir(exist_ok=False)
    host=describe('llama');assert host==read(old73/'llama.json')['model']
    fp=read(old73/'verified.json')
    for k,h in fp.items():assert sha(ROOT/k)==h,k
    write(R/'verified.json',fp);write(R/'rows.json',rows)
    write(R/'llama.json',dict(model=host,seq=seq,reg=reg,cols=cols,words=words))
if __name__=='__main__':material()
