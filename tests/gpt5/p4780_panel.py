"""Orthogonal table order. No response-based selection of prompts or components."""
from p4779_panel import *
old79=R;R=P/'p4780';M=R/'main';release=base/'p4780'
material="""The tennis umpire awarded a point|Dense fog filled the streets
We finished the hockey season undefeated|A strong wind is forecast for tonight
She entered the city marathon|My town had record rainfall
The golfer missed a short putt|A winter storm is expected on Sunday
We won the first set of volleyball|Snow fell across the valley
I raced in the 400 meter final|A sudden shower caught us outside
He blocked a shot at the basketball hoop|The sky is overcast today
Our goalkeeper saved the match|Warm air will move in from the south
Her team won the national soccer title|Thunderstorms are likely tomorrow
The swimmer broke the freestyle record|The weather has turned humid
We saw the first pitch of the baseball game|The cold front is moving east
The boxer lost on points|It has been sunny since morning
My sister played in a tennis final|The storm damaged our roof
Our school won the rugby cup|A high wind warning is in effect
I scored a goal in the last minute|It rained through the weekend
She practiced with the softball team|A blizzard swept through the mountains
The referee blew the final whistle|Snow is expected on Tuesday
They won bronze in the relay|The forecast is warm and sunny
We tied our first football game|It hailed this afternoon
The sprinter won by a second|Fog covered the airport
He went to a baseball tournament|The wind gusts are getting stronger
I won the mixed doubles match|The sky was full of dark clouds
Our basketball team made the finals|Rain is moving in from the west
She tried out for the hockey team|We expect temperatures below zero
I ran the anchor leg of the relay|The air was hot and muggy
The goalkeeper caught the soccer ball|There will be sunshine tomorrow
We beat the other team at cricket|A snowstorm struck at midnight
He won the state championship in wrestling|A thunderstorm is on the way
We finished the cycling race together|The first frost came early
I played golf on a new course|It is very windy near the shore
The volleyball player served an ace|Lightning lit up the clouds
She won the Olympic ski race|A shower passed over the farm
Our team won the basketball playoffs|The afternoon will be mostly cloudy
The referee showed a red card|The forecast predicts heavy snow
He led the race around the track|The rain finally let up
We won in the last inning|A strong breeze is blowing
They lost the championship soccer game|The temperature rose above thirty degrees
I scored in the hockey final|A cold rain started at dawn
Our tennis coach taught us to serve|A hurricane is gaining strength
The football team won by three points|Sunny skies are forecast this week
We held a swimming competition|Sleet covered the sidewalks
She won the five kilometer race|The weather was mild last week
My teammate caught a touchdown pass|A fog bank drifted into the harbor
Our baseball game went into extra innings|A tornado warning has been lifted
I made both free throws|We expect a heat wave
She won a silver medal in gymnastics|The sky turned clear after the storm
We played a match on the soccer field|It has been windy all night
The marathon runner crossed the line|There is a chance of frost
Our team played in a football league|The rain is coming down hard
He won a professional tennis tournament|The sun broke through the fog
I competed in the pole vault|A severe weather warning was issued
I watched the national hockey final|It snowed before breakfast
Our team won the volleyball championship|The temperature will drop tonight
The batter hit a grand slam|The storm moved out to sea
I practiced shooting three pointers|Ice formed during the freezing rain
We lost the last rugby match|It has been cloudy for days
She qualified for the diving finals|The wind changed direction
They won the canoe race|A thunderstorm flooded the park
The boxer defended his title|Heavy snow is falling now
We scored a goal in extra time|The morning forecast calls for showers
The pitcher struck out ten batters|A light breeze cooled the air
She ran her fastest mile on the track|The heat wave has ended
I played singles at the tennis club|A tropical storm crossed the coast
Our team won the football semifinal|The weather is dry and cold""".splitlines()
regions=['other','header','examples','last','selection','quotes','demoCodes','suffix']
def make():
    check_write(R,6<<30);assert not (R/'seal.json').exists()
    from p4778_materials import bank as old
    assert len(material)==64
    x=[s for p in material for s in p.split('|')]
    print('duplicates',set(x)&{s for p in bank+old for s in p.split('|')})
    assert len(set(x))==128 and not set(x)&{s for p in bank+old for s in p.split('|')}
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    rows=[];seq=[];reg=[]
    for i,quotes in enumerate(material):
        # Assign prompt-family factors across blocks, independent of all three within-block orders.
        key=['LR','XY'][i%2];m=(i>>1)&1;h=(i>>2)&1;flip=(i>>3)&1;demo=(i>>4)&1
        alpha='AB'[::1-2*((i>>5)&1)]
        who=names[2+(i%16+i//16*5)%16].split()
        def table(order):
            return ' | '.join(f'{key[q]} = {["sports","weather"][q^m]}' for q in [order,order^1])
        def quote(w,q):
            return ''.join(f'{alpha[k]}: The {w[k]} said, "{q[k]}."\n'for k in range(2))
        for style,H,D,F in ([('full',e>>2,e>>1&1,e&1)for e in range(8)]+
                [('omit',e>>1,e&1,None)for e in range(4)]+[(s,e,None,None)for s in ['once','natural']for e in range(2)]):
          for p in [0,1]:
            txt='';spans=[]
            def add(s,group=0):
                nonlocal txt
                spans.append((len(txt),len(txt)+len(s),group));txt+=s
            add('Give the code for the topic of the selected quote. ' if style!='natural' else 'Use the following codes to classify what each speaker is talking about. ')
            add(table(H),1);add('.\n\n')
            if style!='natural':
                for k,(a,b,sel,r,tgt) in enumerate(demos[demo]):
                    w=['chef','clerk'] if k%2 else ['nurse','guard']
                    add(quote(w,[a,b])+f'Selected: {w[sel]if r else alpha[sel]}\n')
                    if D is not None:add(table(D),2);add('\n')
                    add('Code:');add(' '+key[tgt^m],6);add('\n\n')
            add(quote(who,quotes.split('|')[::1-2*flip]),5)
            cue=who[p] if h else alpha[p]
            add(f'Selected: {cue}' if style!='natural' else ('Which code describes the topic discussed by the '+cue+'?' if h else 'Which code matches the topic of quote '+cue+'?'),4)
            add('\n')
            if F is not None:add(table(F),3);add('\n')
            add('Code:',7)
            tok=tk.encode(txt);seq.append(tok.ids);tags=[]
            for a,b in tok.offsets:
                choices={k for lo,hi,k in spans if k and a<hi and b>lo}
                assert len(choices)<=1
                tags.append(next(iter(choices),0))
            reg.append(tags)
            assert tags.count(1)==7 and tags.count(2)==7*4*(D!=None) and tags.count(3)==7*(F!=None),(tags,txt)
            assert tags[-1]==7 and tok.ids[-1]==25
            rows.append(dict(row=len(rows),slot=i,key=key,mapping=m,mode=h,flip=flip,demo=demo,style=style,H=H,D=D,F=F,pos=p,topic=p^flip,answer=key[p^flip^m],text=txt))
    assert len(set(map(tuple,seq)))==2048 and max(map(len,seq))<256
    for i in range(0,len(seq),32):
        for j,k in [(0,16),(16,24),(24,28),(28,32)]:assert len(set(map(len,seq[i+j:i+k])))==1
    print(len(rows),max(map(len,seq)),flush=True)
    if 'check'in sys.argv:return
    fp=read(old79/'verified.json')
    for f,h in fp.items():assert sha(ROOT/f)==h
    write(R/'verified.json',fp);d=read(old79/'llama.json')
    assert d['model']==describe('llama') and d['words']==words
    write(R/'llama.json',dict(seq=seq,reg=reg,regions=regions,model=d['model'],words=words,cols=d['cols']))
    write(R/'rows.json',rows)
    paths=[ROOT/k for k in read(old79/'seal.json') if k.endswith('.py')]+[R/'llama.json',R/'rows.json',R/'verified.json',prev/'main/lock.json',old79/'final.json',src/'p4780_main.py',src/'p4780_panel.py',R/'protocol.md']
    write(R/'seal.json',{str(k.relative_to(ROOT)):sha(k)for k in paths})
if __name__=='__main__':make()
