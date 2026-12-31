"""P4782: fully matched 4 outputs x 2 topics x 2 referents with and without worked examples."""
from p4781_panel import *
old81=R;R=P/'p4782';M=R/'main';release=base/'p4782'
words=['sports','weather','Sports','Weather','P','T','J','K']
pairs="""The discus thrower took home a medal|Rain swept across the harbor at dusk
We lost a point on a double fault|A snow squall hit the village
He caught the game winning touchdown|Warm winds are expected on Tuesday
She beat the goalkeeper with a header|The morning started with drizzle
Our pitcher struck out the side|A rainbow appeared after the shower
The swimmers raced in adjacent lanes|A gale is blowing along the cliffs
I played in the national handball finals|The storm lasted until daybreak
The point guard had nine assists|Rain is turning to sleet
We came second in the ski relay|The warm spell ended on Monday
I scored twice for the lacrosse team|A lightning storm passed over the lake
He won the junior squash championship|Tomorrow will be dry and sunny
We reached the quarterfinals in tennis|Wind speeds peaked at noon
My team qualified for the soccer playoffs|A bank of fog rolled across the field
They were ahead by four touchdowns|Our first snowfall melted by midday
The gymnast won the vault event|There is a storm off the coast
She led the pack in the road race|A sharp frost is likely overnight
I saved two match points on my serve|It poured all through the night
The referee stopped the boxing match|Thunder echoed in the hills
We won a medal at the skating championships|Freezing fog is possible on Friday
The visiting team scored a field goal|The sun broke through at lunchtime
I finished the half marathon in two hours|The wind shifted to the northeast
My sister got a black belt in karate|It was cloudy and damp all day
The batter struck out swinging|An evening shower soaked the garden
The cyclist broke away on the final climb|Hailstones covered the lawn
Our club won the doubles tournament|The snowstorm is getting stronger
The game went to a penalty shootout|Mild temperatures will return next week
The runner missed the qualifying time|The wind is howling outside
She served for the volleyball championship|The mist cleared by the afternoon
The champion finished five strokes ahead|It rained before the sun came up
I wrestled in the heavyweight division|Heavy snow is expected on the hills
We won a basketball game on the road|The coast is under a storm warning
The hockey puck went into the net|Blue skies returned after two wet days
Our sprinter won the opening heat|The temperature rose above freezing
I trained for a canoe sprint|The night was bitterly cold
He kicked a goal from the halfway line|A shower is moving over the mountains
The relief pitcher got the last out|Tomorrow may bring a blizzard
We won the regional rowing title|It is a hot and humid day
Our goalkeeper made a diving save|A sudden gust scattered the leaves
She cleared the last hurdle easily|The clouds are growing thicker
We beat the league leaders in extra time|A rain band is moving inland
He hit a home run in the ninth inning|A stiff breeze blew all morning
I won my first bowling tournament|Lightning flashed across the valley
The tennis player returned a difficult serve|A new cold front approaches tonight
The rugby team scored its fifth try|A winter storm watch is in effect
She jumped a personal best in the long jump|Wind gusts reached sixty miles per hour
He was the fastest swimmer in his heat|The fog is getting denser
I scored from the three point line|A heat advisory was issued for Sunday
The volleyball match lasted five sets|Snow is blowing across the highway
We won the national water polo championship|The afternoon was cool and clear
The champion won on a technical knockout|There is a chance of thunder tonight
Our baseball game lasted eleven innings|A downpour flooded the basement
She raced in the giant slalom|The last week of March was unusually warm
I finished a full distance triathlon|The weather forecast predicts fog
He scored a goal on a free kick|Ice formed on the roads last night
The crowd watched the Olympic diving final|The wind has eased since noon
She beat the school record in the high jump|A heavy shower passed at sunset
We finished first in the sailing regatta|The weekend forecast is mostly sunny
The archers competed for the national title|The sky turned dark and cloudy
I practiced batting with the softball team|Temperatures are falling rapidly
The football season ended with a victory|The morning was cool and breezy
The referee called a foul in the penalty area|Heavy rainfall is expected overnight
I ran a personal best in the mile|A tropical storm has formed offshore
She was the top scorer in the hockey league|Fresh snow covered the sidewalks
The cyclist crossed the finish line alone|A thunderstorm is moving toward town""".splitlines()
forms=['lower','title','map0','map1']
def make():
    check_write(R,6<<30);assert not (R/'seal.json').exists()
    from p4778_materials import bank as old
    x=[w for q in pairs for w in q.split('|')]
    dup=set(x)&{w for q in old+bank+material+new for w in q.split('|')}
    assert len(pairs)==64 and len(set(x))==128 and not dup,(len(x),dup)
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    cols=[tk.encode(' '+w,add_special_tokens=False).ids for w in words]
    assert all(len(c)==1 for c in cols)
    rows=[];seq=[];reg=[]
    for examples in [1,0]:
      for i,pair in enumerate(pairs):
        flip=i%2;demo=i//2%2;alpha='AB'[::1-2*(i//4%2)]
        order=i//8%2;key=i//16%2;who=names[2+(i%16+i//16*5)%16].split()
        for h in [0,1]:
          for u,form in enumerate(forms):
            labels=words[:2] if u==0 else words[2:4] if u==1 else words[4+2*key:6+2*key][::1-2*(u-2)]
            for p in [0,1]:
                txt='';spans=[]
                def add(v,t=0):
                    nonlocal txt
                    spans.append((len(txt),len(txt)+len(v),t));txt+=v
                def ask(w,q,person,role,ans=None):
                    for k in [0,1]:add(f'{alpha[k]}: The {w[k]} said, "{q[k]}."\n',5 if ans is None else 0)
                    ref='the '+w[person] if role else 'speaker '+alpha[person]
                    add(f'Which label fits the remark by {ref}?',4 if ans is None else 0)
                    add('\nAnswer:',7 if ans is None else 0)
                    if ans is not None:add(' '+labels[ans],6);add('\n\n')
                add(f'For {words[order]} use ');add(labels[order],1)
                add(f' and for {words[1-order]} use ');add(labels[1-order],1);add('.\n\n')
                if examples:
                    for k,(a,b,sel,r,tgt) in enumerate(demos[demo]):
                        ask(['chef','clerk'] if k%2 else ['nurse','guard'],[a,b],sel,r,tgt)
                ask(who,pair.split('|')[::1-2*flip],p,h)
                tok=tk.encode(txt);seq.append(tok.ids);tags=[]
                for lo,hi in tok.offsets:
                    tags.append(next((t for a,b,t in spans if t and lo<b and hi>a),0))
                assert tags.count(4)==9 and tags.count(1)==2 and tags.count(6)==4*examples and tok.ids[-1]==25,(i,txt,tags)
                reg.append(tags)
                rows.append(dict(row=len(rows),slot=i,mode=h,form=form,examples=examples,topic=p^flip,key=key,order=order,
                    answer=labels[p^flip],other=labels[1-p^flip],text=txt))
    assert len(set(map(tuple,seq)))==2048 and max(map(len,seq))<256
    for i,r in enumerate(rows):
        for k in [1,2,4,8]:
            assert reg[i]==reg[i^k],(i,k)
            changed=np.flatnonzero(np.array(seq[i])!=seq[i^k])
            assert set(np.array(reg[i])[changed])==({4} if k in [1,8]else {1,6} if r['examples']else {1}),(i,k)
    print(len(rows),max(map(len,seq)),cols)
    if 'check'in sys.argv:return
    fp=read(old81/'verified.json')
    for f,h in fp.items():assert sha(ROOT/f)==h
    write(R/'verified.json',fp);d=read(old81/'llama.json')
    assert d['model']==describe('llama')
    write(R/'llama.json',dict(seq=seq,reg=reg,model=d['model'],words=words,cols=cols))
    paths=[ROOT/k for k in read(old81/'seal.json') if k.endswith('.py')]+[R/'llama.json',R/'rows.json',R/'verified.json',old81/'final.json',src/'p4782_main.py',src/'p4782_panel.py',R/'protocol.md']
    write(R/'rows.json',rows)
    write(R/'seal.json',{str(k.relative_to(ROOT)):sha(k)for k in paths})
if __name__=='__main__':make()
