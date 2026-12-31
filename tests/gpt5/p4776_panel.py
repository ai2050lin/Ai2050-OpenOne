"""New assignment panels, role and topic independent of first/second and A/B."""
from p4775_panel import *
parent=R;R=P/'p4776';release=base/'p4776';M=R/'main'
words=['music','food','sport','sports','art','country','rock','stone','nation','science','travel','topic','health','business']
forms=['letter','role','description']
people="""doctor|patient|the person providing care|the person receiving care
teacher|student|the person giving lessons|the person taking lessons
buyer|seller|the person paying money|the person receiving money
winner|loser|the person who won|the person who lost
sender|recipient|the person who sent the letter|the person who got the letter
host|guest|the person giving the party|the person attending the party
employer|employee|the person offering the job|the person accepting the job
pilot|passenger|the person flying the plane|the person riding the plane
author|reader|the person writing the book|the person reading the book
parent|child|the older family member|the younger family member
leader|follower|the person giving orders|the person taking orders
interviewer|candidate|the person asking questions|the person answering questions
judge|witness|the person hearing testimony|the person giving testimony
owner|tenant|the person collecting rent|the person paying rent
""".strip().splitlines()
materials="""We tuned our guitars|I boiled the rice
We sang a duet|I kicked the ball
She plays the piano|They baked an apple pie
The band recorded a song|We ran a marathon
I practiced the violin|He fried some eggs
We heard the choir|I won a tennis match
I wrote a melody|She grilled the chicken
The concert began at noon|They played baseball
I played a flute solo|We ate fresh peaches
The guitarist strummed a chord|He scored the winning goal
They rehearsed a symphony|I made a bowl of soup
The drummer kept the beat|They ran a relay race
She sang a lullaby|The chef prepared a salad
Our band released an album|She swam in the finals
My brother plays the cello|We grilled salmon for lunch
The choir sang in harmony|I served an ace at tennis
We practiced a new song|They roasted potatoes
I listened to jazz all night|He hit a home run
The orchestra performed a concerto|She sliced the ripe tomatoes
I tuned the bass guitar|We trained for a triathlon
She composed a violin sonata|He cooked a vegetable stew
The singer held a high note|They played a game of hockey
Our pianist played a waltz|I ordered a cheese pizza
The trumpet solo was brilliant|The team scored a touchdown
We recorded a guitar riff|The bakery sells fresh bread
She sang the national anthem|I practiced my golf swing
The choir rehearsed a hymn|We shared a chocolate cake
I listened to a string quartet|He broke the sprint record
My sister took piano lessons|They served pasta with cheese
The saxophone played the melody|I competed in the high jump
He wrote a jazz composition|She made a fruit salad
The band played an encore|We won the basketball tournament
I learned to play the harp|They ate a spicy curry
The singer recorded a ballad|He trained for a boxing match
We performed a drum solo|She baked sweet cookies
The musicians played a march|The referee awarded a penalty kick
She practiced the clarinet|I had a bowl of noodles
We enjoyed a blues concert|The striker scored twice
The guitarist played a scale|We made strawberry jam
I joined a brass band|She won the singles title at Wimbledon
He arranged a choral piece|They ordered a steak dinner
The violin section played softly|I trained for a rowing race
Our duet ended on a chord|She added garlic to the sauce
They recorded the opening track|We won the volleyball final
The band played a lively tune|He prepared a mushroom omelet
I practiced my banjo solo|The team played a rugby match
She played a classical sonata|We ate warm blueberry muffins
The conductor led the orchestra|He raced in the Olympic pool
We sang the final chorus|The chef roasted a duck
The jazz trio performed live|She played in a football league
I played a new piano piece|We had pancakes for breakfast
He performed an opera aria|The athlete cleared the hurdles
She learned the guitar chords|I made chicken sandwiches
The percussion section kept time|The players competed in badminton
We listened to a piano recital|She served ice cream for dessert
The singer performed a solo|I ran the hundred meters""".splitlines()
def make():
    assert len(materials)==56
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    T=lambda w:tk.encode(' '+w,add_special_tokens=False).ids
    assert all(len(T(k))==1 for k in words)
    rows=[];seq=[];reg=[]
    for i,pair in enumerate(materials):
        part=i//4%2 if i<8 else 2+((i-8)//2+(i%2)*5)%12
        names=people[part].split('|');quotes=pair.split('|')
        for label in range(2):
          for role in range(2):
            for topic in range(2):
                intro=('Give the topic of the selected quote. Choose music, food or sport.\n\n'
                 'A: The nurse said, "We baked bread."\nB: The guard said, "We play tennis."\n'
                 'Selected: A\nTopic: food\nSelected: guard\nTopic: sport\n\n')
                l1,l2=[f'{"AB"[pos^label]}: The {names[pos^role]} said, "{quotes[pos^topic]}."\n'for pos in range(2)]
                for m,form in enumerate(forms):
                    for pos in range(2):
                        cue=['AB'[pos^label],names[pos^role],names[2+(pos^role)]][m]
                        text=intro+l1+l2+'Selected: '+cue+'\nTopic:'
                        y=tk.encode(text);a=len(intro);b=a+len(l1);c=b+len(l2)
                        marks=[1 if end<=a else 2 if end<=b else 3 if end<=c else 4 for _,end in y.offsets];marks[-1]=0
                        assert y.ids[-1]==25
                        target=pos^topic;ans='music'if not target else 'food' if i%2==0 else 'sport'
                        rows.append(dict(row=len(rows),slot=i,rolepair=part,mode=form,pos=pos,label=pos^label,role=pos^role,target=target,answer=ans,cue=cue,text=text))
                        reg.append(marks);seq.append(y.ids)
    assert len(set(map(tuple,seq)))==len(seq)
    for i,x in enumerate(seq):
        assert len(x)==len(seq[i^1]),(rows[i]['cue'],rows[i^1]['cue'],len(x),len(seq[i^1]))
        if i%6<4:assert x[:-4]==seq[i//6*6][:-4]
    print(len(seq),max(map(len,seq)),rows[384])
    if 'check'in sys.argv:return
    check_write(R,6<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    doc=read(parent/'llama.json');assert describe('llama')==doc['model']
    fp=read(parent/'verified.json')
    for f,h in fp.items():assert sha(ROOT/f)==h
    write(R/'verified.json',fp);write(R/'rows.json',rows)
    write(R/'llama.json',dict(seq=seq,reg=reg,cols=[T(w)for w in words],model=doc['model'],words=words))
if __name__=='__main__':make()
