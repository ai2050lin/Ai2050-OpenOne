"""P4775 human-authored paired statements. Swap speaking roles independently of sentence order."""
from p4774_panel import *
old=R;R=P/'p4775';release=base/'p4775'
# Shared music frames, paired with nation and stone contrasts.
lines="""Our choir rehearsed a new arrangement of @|Customs duties vary by country|The tunnel crew drilled through rock
Her encore was a tribute to classic @|The treaty protects a small country|The mason split the rock in half
A local band opened with some lively @|They issued passports across the country|The cliff is mostly volcanic rock
The guitarist taught a class on @|The voters chose who would run the country|Water seeped into cracks in the rock
My favorite album blends jazz with @|This country became independent in May|Fossils were visible in the rock
The radio station airs vintage @|Foreign diplomats left the country|The stream polished a piece of rock
The concert ended with a burst of @|A visa lets you enter the country|The lava hardened into black rock
The orchestra tried a fresh take on @|The country sent its ambassador home|The climbers clung to a slab of rock
We danced to an hour of @|The parliament serves the whole country|The glacier carved grooves in the rock
The drummer grew up listening to @|The refugees applied to enter the country|The cave walls consist of bare rock
The club booked two nights of @|There is one capital city in this country|The miners found gold in the rock
That record shop specializes in rare @|The constitution defines how the country is governed|The road was cut into solid rock
The singer made her debut in @|A new president now leads that country|Moss covered the surface of the rock
His latest single mixes pop and @|The country trades with its northern neighbor|The impact broke the rock apart
They tuned the car radio to @|This country has a seat at the United Nations|The quarry produces crushed rock
The festival devoted Friday to @|The country granted citizenship to refugees|The drill bit hit a layer of rock
The choir recorded a medley inspired by @|The country uses its own currency|The waves left a smooth shelf of rock
The new playlist starts with modern @|The army crossed into another country|The eagles nested on a ledge of rock
The guitarist returned to his roots in @|The country negotiated a border agreement|The hammer left a dent in the rock
Her vocal style owes a lot to @|A general election is due in the country|The volcano buried the village in molten rock
The jukebox played nonstop @|The country adopted a national anthem|A sample of rock went to the geology lab
We bought tickets for a night of @|The country joined a regional trade union|The landslide left a heap of rock
The DJ followed the blues set with @|The border crossing leads into a different country|The valley floor is exposed rock
Her first tour celebrated the history of @|The country elected a new parliament|The fault runs through ancient rock
The studio released an anthology of @|The country signed a peace accord|A chunk of rock fell from the ridge
My sister sings a mix of soul and @|A neighboring country opened its border|The weight of the ice fractured the rock
Our local station switched from jazz to @|The president returned to his home country|The canyon exposes layers of red rock
The crowd cheered for another set of @|The country has an elected head of state|The rock contained a vein of silver
That melody is a staple of @|This country has embassies overseas|The bridge is anchored in bedrock and rock
The band won an award for best album in @|The country declared its sovereignty|The seawater gradually eroded the rock
The opening act played acoustic @|This country is ruled by a queen|The earthquake displaced a mass of rock
We spent the evening singing along to @|The new laws apply across the country|The mason carved steps into the rock
The touring group performs mostly @|The country hosted a diplomatic summit|The coast is a steep wall of rock
Our dance instructor picked a track from @|This country shares two borders|A streak of quartz cuts across the rock
The songwriter helped popularize @|The country levied tariffs on imports|An avalanche sent rock into the valley
Their live show combines folk and @|The country won its independence peacefully|The crew blasted a passage through rock
She built her recording career around @|That country is a member of the alliance|The reef sits on limestone rock
His debut concert paid homage to @|We needed a passport to leave the country|Sand accumulated beneath a shelf of rock
The brass section added swing to @|The country has a national legislature|The statue was hewn from a single rock
At the recital he played a selection of @|That country recognized the new government|The sample contained fragments of dark rock
The radio show explores the sound of @|The country ratified the treaty|The builders used blocks of quarried rock
The summer tour featured a blend of reggae and @|The country sent a delegation abroad|The train passes through a cut in the rock
A record label signed three new acts in @|The country opened an embassy in Paris|The hillside is covered in loose rock
Her concert program includes traditional @|The king visited a neighboring country|The waterfall flows over a face of rock
The final song was a salute to @|The country holds elections every five years|The sculptor chose a block of hard rock
The house band entertained us with @|The country applied for membership in the union|The riverbed consists of smooth rock
That instrumental album was influenced by @|The country has a written constitution|The slope is made of sedimentary rock
Fans at the arena sang along to classic @|The minister represents the country abroad|The miners tunneled into the rock""".replace("bedrock and rock","solid rock").splitlines()
roles=[('doctor','physician'),('lawyer','attorney'),('student','pupil'),('teacher','educator'),('author','writer'),('reporter','journalist'),('chef','cook')]
modes=['letter','ordinal','literal','alias','plain','trap']
def make():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'));d=read(old/'llama.json')
    assert len(lines)==48
    rs=[];seq=[];reg=[]
    oldtexts={r['clause']for r in read(old/'rows.json')}
    for f in ['discovery','country','rock']:
        focus='country' if f!='rock' else f
        for i,triple in enumerate(C.splitlines()[:16] if f=='discovery' else lines):
            clauses=triple.replace('@',focus).split('|')[::1 if focus=='country' else 2][:2]
            if f!='discovery':assert not any(x+'.' in oldtexts for x in clauses),clauses
            names=[roles[i%7],roles[(i+1+i//12)%7]]
            for order in range(2):
              for role in range(2):
                for mode in modes:
                  plain=mode=='plain';trap=mode=='trap'
                  header='Give the topic of the selected quote. Ignore the tags.\nPossible topics include nation, stone, '+('paper' if trap else 'music')+', food and sport.\n\n'
                  def line(a,s,x,tag):
                      return (''if plain else 'AB'[a]+': ')+f'The {s} said, "{x}." (tag: {tag})\n'
                  example=line(0,'pilot','I baked fresh bread','paper')+line(1,'guard','I play tennis','paper')
                  demo=['pilot','guard'] if plain else ['A','B']
                  head=header+example+f'Selected: {demo[0]}\nTopic: food\nSelected: {demo[1]}\nTopic: sport\n\n'
                  la,lb=[line(k,names[k^role][0],clauses[k^order],'music'if trap and k==0 else 'paper')for k in range(2)]
                  for pick in range(2):
                    target=names[pick^role]
                    cue=dict(letter='AB'[pick],ordinal=['first','second'][pick],literal=target[0],alias=target[1],trap='AB'[pick],plain='the quote from the '+target[1])[mode]
                    text=head+la+lb+'Selected: '+cue+'\nTopic:'
                    y=tk.encode(text);a=len(head);b=a+len(la);c=b+len(lb)
                    mark=[1 if end<=a else 2 if end<=b else 3 if end<=c else 4 for _,end in y.offsets]
                    mark[-4]=5;mark[-1]=0
                    assert tk.decode([y.ids[-4]])==' '+cue.split()[-1] and y.ids[-1]==25
                    ans='music'if pick==order else ('nation'if focus=='country'else 'stone')
                    rs.append(dict(row=len(rs),family=f,slot=i,order=order,role=role,mode=mode,pick=pick,cue=cue,answer=ans,text=text))
                    seq.append(y.ids);reg.append(mark)
    for j,y in enumerate(seq):
        assert len(y)==len(seq[j^1])==len(seq[(j//48)*48+(j%48+24)%48])
        assert sum(a!=b for a,b in zip(y,seq[j^1]))==1
        if j%12<8:assert y[:-4]==seq[j//12*12][:-4]
    assert len(set(map(tuple,seq)))==len(rs)
    print(len(rs),max(map(len,seq)),rs[776])
    if 'check'in sys.argv:return
    check_write(R,6<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()and describe('llama')==d['model']
    fp=read(old/'verified.json')
    for k,h in fp.items():assert sha(ROOT/k)==h,k
    write(R/'verified.json',fp);write(R/'rows.json',rs);write(R/'llama.json',dict(model=d['model'],seq=seq,reg=reg,cols=d['cols'],words=words))
if __name__=='__main__':make()
