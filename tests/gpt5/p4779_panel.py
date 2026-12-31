"""P4779. Each new pair fully crosses output lexicon, ordering, binding, cue and choice."""
from p4778_panel import *
old78=R;R=P/'p4779';M=R/'main';release=base/'p4779'
words=list("LRXY")
bank="""I kicked the winning penalty|It poured for two hours
The league suspended the pitcher|A cold snap froze the lake
The runner passed the finish line|A dust storm swept into town
Our goalkeeper blocked three shots|The sky was gray with rain
The match went into extra time|The heat index rose to ninety
My basketball coach called a timeout|A warm breeze came from the sea
We won the school track meet|Freezing drizzle coated the trees
The swimmer won the bronze medal|A tornado warning was issued
They took the lead in the soccer final|Rain is likely this evening
She cleared the bar in pole vault|A winter storm moved inland
He scored a hat trick in hockey|Sleet is falling on the roof
Her team won the softball title|The fog has lifted
We attended a rugby tournament|Tomorrow should be mild and dry
The tennis match ended in a tie break|A storm is brewing offshore
The quarterback threw a touchdown pass|Today will be cloudy and cool
He set the pace in the bike race|Winds reached sixty miles per hour
I hit a double in the ninth inning|It was a frosty night
She won the downhill ski race|The rain clouds moved east
The goalie made a diving save|The temperature fell sharply
My teammate broke the relay record|There was thunder at midnight
Our team won in overtime|The morning forecast was sunny
The tennis champion lost a set|The region is experiencing a drought
We took part in a road race|It began to snow at dusk
He won the national boxing title|The air is unusually humid
The coach benched our top scorer|A violent storm hit the port
The referee awarded a penalty|It is raining on the coast
She beat the defending golf champion|Light snow is expected overnight
I joined a basketball league|There is a frost warning
We qualified for the soccer playoffs|Gale force winds are expected
The catcher dropped the baseball|The weather turned cold
He won the final lap of the race|There was a break in the clouds
The volleyball team won in five sets|A cyclone is forming at sea
She completed the marathon in record time|It is a bright sunny day
My opponent won the wrestling title|A snow squall reduced visibility
I scored a basket at the buzzer|Storms are expected after dark
The crowd celebrated the winning goal|The air turned cold and damp
The batter struck out twice|The sky was clear before dawn
We took silver in the rowing event|The weather forecast predicts hail
The track team raced on Saturday|Rain has been falling for days
He threw the discus in the Olympics|A tropical storm made landfall
I beat my rival on the tennis court|The cold front brought snow
We won the championship on penalties|Heavy showers are moving inland
The coach chose our starting lineup|The heat wave lasted ten days
She won the backstroke event|The sun came out at midday
The cyclist won the mountain stage|Fog is expected near the river
A baseball umpire called a strike|The wind has died down
We held a charity football match|It drizzled all morning
They won the doubles title at Wimbledon|Clouds are moving across the sky
The boxer won by knockout|Snowflakes drifted down at sunset
She finished first in the hurdles|The forecast calls for high winds
I made a free throw in basketball|A thunderstorm woke us up
The soccer league begins today|A heavy mist hung over the bay
Our pitcher threw a perfect game|The temperature is near freezing
The runner took gold in the sprint|The sky grew dark before the storm
He plays defense for the hockey team|It will be hot tomorrow
We watched a professional tennis match|A bolt of lightning struck a tree
I won the archery tournament|The storm is heading out to sea
The striker missed an open goal|It rained every day this week
We practiced our volleyball serves|The afternoon forecast calls for sun
Our captain lifted the football trophy|A blizzard closed the highway
She broke the national swimming record|The breeze turned into a gale
He won a medal in figure skating|It is a wet and windy evening
The basketball team reached the finals|Cloud cover increased overnight
My teammate scored in the last minute|A tropical depression formed overnight""".splitlines()
demos=[
 [('Rain flooded the park','We won at tennis',0,0,1),('I hit a home run','The wind is strong',0,1,0),('Snow is falling','I play soccer',1,0,0),('I ran a race','It is foggy',1,1,1)],
 [('We played football','It was a rainy night',1,1,1),('A storm is coming','She played tennis',1,0,0),('He scored in baseball','It snowed today',0,1,0),('The sun is shining','She ran a race',0,0,1)]]
def make():
    from p4778_materials import bank as old
    check_write(R,6<<30);assert not (R/'seal.json').exists()
    assert len(bank)==64 and len({w for b in bank+old for w in b.split('|')})==256
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    rows=[];seq=[]
    for i,pair in enumerate(bank):
        flip=i%2;demo=(i//2)%2;alpha='AB'[::1-2*((i//4)%2)]
        who=names[2+(i%16+i//16)%16].split()
        for key in ['LR','XY']:
          for order in [0,1]:
           for m in [0,1]:
            code=key[::1-2*m]
            table=' | '.join(f'{key[b]} = {["sports","weather"][m^b]}'for b in [order,1-order])
            def part(u,v,p,h):
                cue=u[p] if h else alpha[p]
                return ''.join(f'{alpha[j]}: The {u[j]} said, "{v[j]}."\n'for j in range(2))+f'Selected: {cue}\n{table}\nCode:'
            intro='Give the code for the topic of the selected quote. '+table+'.\n\n'
            for k,(x,y,p,h,ans) in enumerate(demos[demo]):
                intro+=part(['chef','clerk'] if k%2 else ['nurse','guard'],[x,y],p,h)+' '+code[ans]+'\n\n'
            for h in range(2):
              for p in range(2):
                txt=intro+part(who,pair.split('|')[::1-2*flip],p,h)
                rows.append(dict(row=len(rows),key=key,slot=i,rolepair=(i%16+i//16)%16,demo=demo,order=order,mapping=m,flip=flip,mode=h,pos=p,topic=p^flip,answer=code[p^flip],rank=p^flip^m^order,text=txt))
                seq.append(tk.encode(txt).ids)
    assert len(set(map(tuple,seq)))==len(rows)==2048
    assert all(len(set(map(len,seq[h:h+32])))==1 for h in range(0,len(seq),32))
    assert all(v[-1]==25 and len(v)<256 for v in seq)
    cols=[tk.encode(' '+w,add_special_tokens=False).ids for w in words]
    assert all(len(c)==1 for c in cols)
    print(len(rows),max(map(len,seq)),cols,flush=True)
    fp=read(old78/'verified.json')
    for f,h in fp.items():assert sha(ROOT/f)==h
    write(R/'verified.json',fp)
    doc=read(old78/'llama.json');assert describe('llama')==doc['model']
    write(R/'llama.json',dict(seq=seq,reg=[[0]*len(s)for s in seq],model=doc['model'],words=words,cols=cols))
    write(R/'rows.json',rows)
    paths=[ROOT/k for k in read(old78/'seal.json') if k.endswith('.py')]+[R/'llama.json',R/'rows.json',R/'verified.json',prev/'main/lock.json',old78/'final.json',src/'p4779_main.py',src/'p4779_panel.py',R/'protocol.md']
    write(R/'seal.json',{str(k.relative_to(ROOT)):sha(k)for k in paths})
if __name__=='__main__':make()
