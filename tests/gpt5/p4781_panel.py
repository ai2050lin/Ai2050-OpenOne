"""P4781. New quote pairs. Keep each order reversal within the same register and width."""
from p4780_panel import *
old80=R;R=P/'p4781';M=R/'main';release=base/'p4781'
words=words+['sports','weather']
new="""Our forward scored twice in the semifinal|A cold snap damaged the crops
She set a record in the long jump|Strong gusts closed the coastal bridge
We played lacrosse on the school field|The storm brought strong winds
Our tennis team swept the doubles matches|The valley was covered in mist
Their captain scored the deciding goal|Daytime temperatures will rise sharply
I made the varsity basketball team|The forecast says snow by midnight
The home team won the baseball series|Light rain is likely after lunch
We trained for the swimming finals|The wind shook the windows
He pitched seven innings without a run|Heavy fog delayed the flight
The hockey goalie stopped every shot|A warm front arrived this morning
She took first place in the triathlon|The weather is perfect for a picnic
The referee gave us a penalty kick|A gust of wind blew my hat away
We won our third volleyball title|Hail fell across the county
My brother ran the last leg of the race|A blanket of snow covered the village
Her gymnastics routine earned a gold medal|The air was still and humid
The pitcher allowed only two hits|The evening forecast predicts rain
He served an ace at match point|The hurricane is moving north
The soccer match ended in a draw|Clouds gathered over the mountains
I swam the butterfly in the relay|A thunderstorm flooded the roads
My team won the cricket final|The skies cleared around noon
The skier finished the downhill race|A mild breeze came from the east
We played three rounds of golf|They expect a hard freeze tonight
She broke the pool record in freestyle|It snowed through the afternoon
The basketball game went to overtime|A violent storm passed through town
Our defender cleared the ball off the line|Freezing rain is in the forecast
The boxer won the middleweight title|We woke to a sunny morning
He crossed the finish line in second place|The coldest day of winter is coming
The volleyball team lost the first set|There was thunder in the distance
The football coach announced the starters|A humid air mass arrived yesterday
I competed in a local cycling event|Light snow is falling over the hills
A penalty decided the hockey championship|Record heat is expected in the capital
The umpire ruled the runner safe|A dense fog advisory was issued
The marathon drew thousands of runners|Cloudy skies are expected all week
I hit the winning shot in overtime|A tornado struck the southern suburbs
The striker scored a hat trick|The weekend will be warm and dry
She won the city badminton tournament|A rainstorm swept over the island
He cleared the bar in the high jump|The wind dropped after sunset
We took the lead in the first inning|A cold front will arrive by evening
They lost the rugby final by one point|The sunshine melted the snow
Our relay team qualified for nationals|The weather is turning colder
We cheered at the basketball playoffs|Scattered showers are expected
My doubles partner served for the match|The overnight frost killed the flowers
He won the diving competition|We had a week of heavy rain
Our school hosted a track meet|A winter weather warning was posted
The goalkeeper blocked the penalty|It was unusually cold for July
I knocked in two runs with a double|The sky was gray and overcast
She scored the winning basket|There is a risk of hail today
We raced in a rowing regatta|The morning fog has lifted
The tennis tournament begins on Saturday|A severe thunderstorm is approaching
Our archery team won silver|The forecast shows clear skies
The swimmer qualified for the Olympics|We had thunder and lightning last night
He kicked the longest field goal|A strong north wind is blowing
She won all three fencing matches|The first snowfall came in November
The cyclist took the yellow jersey|The temperature dropped after the rain
We tied the score in the final quarter|There will be a heat wave next week
My opponent missed the last putt|The storm clouds have disappeared
I played shortstop in the baseball game|The wind chill is below zero
Our champion defended her boxing title|It was a rainy afternoon
He won the hundred meter sprint|A tropical storm is gathering strength
The ice hockey team won the league|The sky cleared after a shower
Our team scored on a corner kick|Heavy rain will continue overnight
The athlete broke the javelin record|A blizzard is approaching the city
The umpire called the last pitch a ball|Sunny weather is expected tomorrow
We won the beach volleyball tournament|Temperatures stayed below freezing""".splitlines()
def make():
    check_write(R,6<<30);assert not (R/'seal.json').exists()
    from p4778_materials import bank as old
    x=[w for q in new for w in q.split('|')]
    assert len(new)==64 and len(set(x))==128
    assert not set(x)&{w for q in old+bank+material for w in q.split('|')},set(x)&{w for q in old+bank+material for w in q.split('|')}
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    rows=[];seq=[];reg=[]
    for style in ['full','guided','bare','direct']:
      for i,quotes in enumerate(new):
        key=['LR','XY'][i%2];m=(i>>1)&1;h=(i>>2)&1;flip=(i>>3)&1;demo=(i>>4)&1
        alpha='AB'[::1-2*((i>>5)&1)]
        who=names[2+(i%16+i//16*5)%16].split()
        D=(i%2)^flip^demo
        def table(order):
            if style=='direct':return ['sports or weather','weather or sports'][order]
            return ' | '.join(f'{key[q]} = {["sports","weather"][q^m]}' for q in [order,order^1])
        def quote(w,q):
            return ''.join(f'{alpha[k]}: The {w[k]} said, "{q[k]}."\n'for k in range(2))
        def ask(w,p):
            cue=w[p] if h else alpha[p]
            if style=='full':return f'Selected: {cue}'
            who0='the '+cue if h else 'speaker '+cue
            if style=='direct':return f'What is {who0} talking about?'
            return f'Which code fits the remark by {who0}?'
        for H in [0,1]:
         for F in ([0,1] if style=='full' else [None]):
          for p in [0,1]:
            txt='';spans=[]
            def add(s,group=0):
                nonlocal txt
                spans.append((len(txt),len(txt)+len(s),group));txt+=s
            add({'full':'Give the code for the topic of the selected quote. ','direct':'Classify each remark as ','guided':'Use this key for all the interviews. ','bare':'Use this key for all the interviews. '}[style])
            add(table(H),1);add('.\n\n')
            if style in ['full','guided']:
                for k,(a,b,sel,r,tgt) in enumerate(demos[demo]):
                    w=['chef','clerk'] if k%2 else ['nurse','guard']
                    question='Selected: '+(w[sel] if r else alpha[sel]) if style=='full' else 'Which code fits the remark by '+('the '+w[sel] if r else 'speaker '+alpha[sel])+'?'
                    add(quote(w,[a,b])+question+'\n')
                    if style=='full':add(table(D),2);add('\n')
                    add('Code:');add(' '+key[tgt^m],6);add('\n\n')
            add(quote(who,quotes.split('|')[::1-2*flip]),5)
            add(ask(who,p),4);add('\n')
            if F is not None:add(table(F),3);add('\n')
            add('Topic:'if style=='direct'else'Code:',7)
            tok=tk.encode(txt);seq.append(tok.ids);tags=[]
            for a,b in tok.offsets:
                choices={k for lo,hi,k in spans if k and a<hi and b>lo}
                assert len(choices)<=1
                tags.append(next(iter(choices),0))
            reg.append(tags)
            answer=words[4+(p^flip)] if style=='direct'else key[p^flip^m]
            rows.append(dict(row=len(rows),slot=i,key=key,mode=h,topic=p^flip,style=style,H=H,D=D if F!=None else None,F=F,answer=answer,text=txt))
    assert len(set(map(tuple,seq)))==1280 and max(map(len,seq))<256
    for i,r in enumerate(rows):
        for k in [1,2,4]if i<512 else [1,2]:
            assert reg[i]==reg[i^k] and set(np.array(reg[i])[np.array(seq[i])!=np.array(seq[i^k])])=={4 if k==1 else 3 if i<512 and k==2 else 1},(i,k)
    cols=[tk.encode(' '+w,add_special_tokens=False).ids for w in words]
    print(len(rows),max(map(len,seq)),cols);assert all(len(c)==1 for c in cols)
    if 'check'in sys.argv:return
    fp=read(old80/'verified.json')
    for f,h in fp.items():assert sha(ROOT/f)==h
    write(R/'verified.json',fp);d=read(old80/'llama.json')
    assert d['model']==describe('llama')
    write(R/'llama.json',dict(seq=seq,reg=reg,regions=regions,model=d['model'],words=words,cols=cols))
    write(R/'rows.json',rows)
    paths=[ROOT/k for k in read(old80/'seal.json') if k.endswith('.py')]+[R/'llama.json',R/'rows.json',R/'verified.json',old80/'final.json',src/'p4781_main.py',src/'p4781_panel.py',R/'protocol.md']
    write(R/'seal.json',{str(k.relative_to(ROOT)):sha(k)for k in paths})
if __name__=='__main__':make()
