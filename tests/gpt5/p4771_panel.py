"""English cloze and in-sentence meaning, fixed named B31 coordinates."""
from p4770_panel import *
prior70=R;R=P/'p4771';release=base/'p4771'
G8=[11873,1978]
types=['state','rural','music','transport']
voc=['country','vehicle','city','jazz','animal','nation','countryside','music','transport','paper','car','rural']
state="""Chile Ghana Sweden Thailand Canada Brazil Kenya Japan Spain Peru Italy France Mexico Germany Finland Portugal Argentina Poland Egypt Morocco Norway Vietnam China India Australia Austria Cuba Iceland Greece Romania Indonesia Ireland Denmark Belgium Nepal Uruguay Hungary Colombia Pakistan Tanzania"""
town="""Madrid London Paris Tokyo Beijing Chicago Mumbai Berlin Boston Rome Cairo Toronto Warsaw Munich Copenhagen Milan Shanghai Houston Bangkok Dublin Lisbon Porto Hamburg Glasgow Moscow Budapest Sydney Vienna Helsinki Atlanta Miami Prague Seoul Nairobi Amsterdam Montreal Detroit Liverpool Dallas Kyoto"""
cars="""van bus truck motorcycle ambulance taxi helicopter tractor scooter jeep airplane minivan bulldozer tram train bicycle limousine convertible snowmobile pickup automobile car skateboard sedan moped yacht submarine forklift lorry boat hovercraft canoe sailboat tanker wagon tricycle glider seaplane motorbike carriage"""
animal="""cat dog horse cow elephant sheep bear tiger deer lion whale panther rabbit giraffe monkey goat pig zebra donkey camel mouse kangaroo dolphin wolf panda kitten rhino fox buffalo puppy cheetah shark badger leopard turtle gorilla pony seal otter hippo"""
rural="""They left the crowded capital for a quiet life in the _.
The shepherd lived far out in the _.
Her farmhouse was deep in the _.
We escaped the suburbs for a weekend in the _.
Surrounded by fields, the cottage stood in the _.
The dairy farmer grew up in the _.
There were no skyscrapers out here in the _.
They fled the urban noise and settled in the _.
The nearest town was miles away from our home in the _.
He swapped his downtown flat for a farm in the _.
Our cabin was tucked away in the _.
We drove past wheat fields on a day out in the _.
She traded her apartment for a cottage in the _.
Cows grazed outside their little house in the _.
He enjoyed the peace of living out in the _.
The children left the metropolis to visit a farm in the _.
Their rural retreat lay deep in the _.
They dreamed of growing vegetables out in the _.
The manor was far from town, out in the _.
She preferred open fields and life in the _.
They moved beyond the last suburb into the _.
We watched sheep from a barn in the _.
The inn was surrounded by pastures in the _.
He retired from urban life to a ranch in the _.
They kept horses at their estate in the _.
We took a break from downtown to picnic in the _.
A dirt road led to a village out in the _.
The rural school served families scattered across the _.
She left the skyscrapers behind to live in the _.
They spent summer away from town in the _.
No buses reached their remote farm out in the _.
The orchard lay beyond the suburbs in the _.
She enjoyed long walks among the meadows in the _.
He went fishing near a farmhouse out in the _.
We rented a secluded cottage in the _.
They moved away from traffic to a hamlet in the _.
The silence was a benefit of living in the _.
We passed tractors on a drive through the _.
The thatched cottage stood far out in the _.
Her neighbors were farmers out in the _."""
urban="""The subway crossed the crowded _.
Skyscrapers filled the heart of the _.
Millions lived in this sprawling _.
The mayor governed the entire _.
The urban skyline defined the _.
Downtown offices filled the center of the _.
The metro ran beneath the _.
New York is a densely populated _.
The metropolis was a huge _.
Tall office towers dominated the _.
He moved from a remote farm to the big _.
The downtown district was the heart of the _.
Urban planners redesigned the _.
The municipal council ran the _.
The subway connected neighborhoods across the _.
We took the train from our village into the big _.
The busy downtown streets formed the core of the _.
Apartment towers rose across the crowded _.
Buses linked the suburbs to the inner _.
He moved to the bustling _.
The mayor opened a park in the center of the _.
She left the farm to live downtown in the _.
The metropolitan skyline stretched across the _.
Thousands commute downtown into the _.
The capital is the largest _.
Traffic lights lined the streets of the _.
Urban development transformed the _.
The metro served every district of the _.
She wanted skyscrapers and life in the big _.
The mayor welcomed visitors to the _.
The urban population grew in the _.
They moved from a village into a crowded _.
The skyscraper stood in the center of the _.
The downtown skyline lit up the _.
Tourists took a subway around the _.
He left his rural hometown for the big _.
Tower blocks filled the inner _.
Heavy traffic clogged the streets of the _.
The mayor proposed a new subway for the _.
The urban district lay in the heart of the _."""
singers="""Dolly Parton|Johnny Cash|Willie Nelson|Garth Brooks|Hank Williams|George Strait|Loretta Lynn|Reba McEntire|Tim McGraw|Merle Haggard|Carrie Underwood|Alan Jackson|Tammy Wynette|Brad Paisley|Shania Twain|Kenny Chesney|Waylon Jennings|Patsy Cline|Keith Urban|Luke Bryan|Miranda Lambert|Conway Twitty|Kacey Musgraves|Blake Shelton|Toby Keith|Randy Travis|Vince Gill|Brooks and Dunn|Faith Hill|Luke Combs|Trisha Yearwood|Clint Black|Dwight Yoakam|Martina McBride|George Jones|Emmylou Harris|Buck Owens|Eric Church|Glen Campbell|Charley Pride"""
jazz="""Miles Davis|John Coltrane|Duke Ellington|Louis Armstrong|Charlie Parker|Ella Fitzgerald|Bill Evans|Thelonious Monk|Dizzy Gillespie|Herbie Hancock|Dave Brubeck|Oscar Peterson|Count Basie|Horace Silver|Chet Baker|Stan Getz|Art Blakey|Wynton Marsalis|Benny Goodman|Sonny Rollins|Ornette Coleman|Chick Corea|Charles Mingus|Wayne Shorter|Keith Jarrett|Sarah Vaughan|Cannonball Adderley|Wes Montgomery|Bud Powell|Coleman Hawkins|Lester Young|Dexter Gordon|Max Roach|John Scofield|Django Reinhardt|McCoy Tyner|Art Tatum|Clifford Brown|Paul Desmond|Elvin Jones"""
def bank():
    lists=[state.split(),town.split(),rural.splitlines(),urban.splitlines(),singers.split('|'),jazz.split('|'),cars.split(),animal.split()]
    assert all(len(set(x))==len(x)==40 for x in lists),list(map(len,lists))
    for i in range(40):
        for k in range(4):
            a,b=lists[2*k][i],lists[2*k+1][i]
            if k==0:a,b=[f'{x} is a _.'for x in [a,b]]
            if k==2:a,b=[f'{x} is known for playing _ music.'for x in [a,b]]
            if k==3:a,b=[f'The {x} is a type of _.'for x in [a,b]]
            yield i,k,a,b
def prepare():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    def enc(x):return tk.encode(' '+x,add_special_tokens=False).ids
    cols=list(map(enc,voc));assert all(len(q)==1 for q in cols)
    rows=[];seq=[];reg=[]
    for slot,k,a,b in bank():
        target='vehicle'if k==3 else 'country';foil=['city','city','jazz','animal'][k]
        def emit(text,region,pos,task,answer,options,rev,side):
            z=tk.encode(text);l=text.rindex(region);h=l+len(region)
            assert z.ids[pos]==enc(w)[0]
            r=[2 if j==pos else 1 if left<h and right>l else 0 for j,(left,right)in enumerate(z.offsets)]
            assert r.count(2)==1 and 1 in r and z.ids[-1]==25
            seq.append(z.ids);reg.append(r)
            rows.append(dict(text=text,slot=slot,domain=types[k],pair=slot*4+k,rev=rev,side=side,task=task,answer=answer,options=options,source=pos,token=z.ids[pos],target=target,train=slot<8))
        for side,sent in enumerate([a,b]):
            lead="Fill in the blank with one word.\nSentence: A rose is a _.\nAnswer: flower\nSentence: A robin is a _.\nAnswer: bird\n"
            for rev in [0,1]:
                for mode in ['neutral','quote','choice']:
                    w='paper'if mode=='neutral'else target
                    words=[w,foil][::-1 if rev else 1]
                    line=('Options'if mode=='choice'else 'Quote')+': '+' or '.join(words)+'.'
                    text=lead+line+'\nSentence: '+sent+'\nAnswer:'
                    pos=tk.encode(text).ids.index(enc(w)[0])
                    emit(text,sent,pos,mode,[target,foil][side],[target,foil],rev,side)
        for rev in [0,1]:
            for mode in ['context','alternate']:
                w=target if mode=='context'else ['nation','countryside','live','car'][k]
                sent=a.replace('_',w);opts=['nation','countryside','music','transport']
                text='What is the topic of this sentence?\nSentence: '+sent+'\nOptions: '+', '.join(opts[::-1 if rev else 1])+'.\nAnswer:'
                pos=tk.encode(text).ids.index(enc(w)[0])
                emit(text,sent,pos,mode,opts[k],opts,rev,0)
    assert len(set(map(tuple,seq)))==2560
    for i in range(0,len(rows),16):
        for q in range(0,12,3):
            x,y,z=seq[i+q:i+q+3];assert len(x)==len(y)==len(z) and sum(a!=b for a,b in zip(x,y))==sum(a!=b for a,b in zip(y,z))==1
        for q in [12,14]:
            x,y=seq[i+q:i+q+2];assert len(x)==len(y)and sum(a!=b for a,b in zip(x,y))==1
    print(len(rows),max(map(len,seq)),rows[514])
    if 'check'in sys.argv:return
    check_write(R,6<<30);R.mkdir(exist_ok=False)
    identity=read(prior70/'verified.json')
    for file,h in identity.items():assert sha(ROOT/file)==h
    model=read(prior70/'llama.json')['model'];assert model==describe('llama')
    write(R/'verified.json',identity);write(R/'rows.json',rows)
    write(R/'llama.json',dict(model=model,seq=seq,reg=reg,cols=cols,words=voc,groups=read(prior70/'llama.json')['groups']))
if __name__=='__main__':prepare()
