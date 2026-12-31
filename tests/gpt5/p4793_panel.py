from p4793_verify import *
from tools.power_analysis import n_required
# 4 discovery, 3 donor, remainder receiver. Labels never shown.
table="""measure|time|time seconds minutes hours duration interval intervals elapsed speed|stopwatch;hourglass;chronometer;sundial;timer;clock;stop clock;digital stopwatch;wristwatch;pendulum clock;chess clock;mechanical chronograph;kitchen timer;water clock;atomic clock;marine chronometer
measure|length|length lengths distance distances height width diameter dimensions size thickness depth|ruler;yardstick;tape measure;micrometer;measuring tape;caliper;meter stick;steel rule;laser rangefinder;folding ruler;measuring wheel;vernier caliper;depth gauge;tailor's tape;odometer;digital caliper
measure|pressure|pressure pressures|barometer;manometer;sphygmomanometer;tire gauge;pressure gauge;aneroid barometer;blood pressure monitor;mercury barometer;digital manometer;tyre pressure gauge;Bourdon gauge;vacuum gauge;tonometer;altimeter;barograph
measure|temperature|temperature temperatures fever heat|thermometer;pyrometer;thermocouple;thermistor;clinical thermometer;infrared thermometer;temperature probe;mercury thermometer;ear thermometer;oven thermometer;digital thermometer;weather thermometer;forehead thermometer;thermal sensor;rectal thermometer;resistance thermometer
measure|electric|voltage current resistance power potential electricity electrical frequency impedance capacitance energy|voltmeter;ammeter;ohmmeter;multimeter;galvanometer;wattmeter;clamp meter;megohmmeter;digital voltmeter;analog ammeter;electrometer;capacitance meter;electricity meter;impedance analyzer;oscilloscope;LCR meter
measure|mass|weight mass weights masses|balance scale;kitchen scale;weighing scale;beam balance;digital scale;platform scale;bathroom scale;spring scale;analytical balance;postal scale;luggage scale;weighbridge;triple beam balance;laboratory balance;baby scale;crane scale
measure|volume|volume volumes liquid liquids fluid fluids capacity amounts quantity quantities|graduated cylinder;measuring cup;burette;pipette;measuring spoon;volumetric flask;measuring jug;medicine cup;measuring cylinder;graduated pipette;liquid measuring cup;measuring glass;micropipette;volumetric pipette;jigger
cut|wood|wood wooden trees tree branches logs timber lumber plants shrubs boards firewood hedges|handsaw;chainsaw;pruning saw;axe;crosscut saw;bow saw;table saw;hatchet;coping saw;tenon saw;pole saw;felling axe;logging saw;rip saw;hedge trimmer;tree pruner
cut|food|food foods meat meats vegetables fruit fruits bread pizza cheese fish potatoes steak chicken herbs cake dough pastry noodles pasta onions apples sushi watermelon eggs|bread knife;cleaver;pizza cutter;chef's knife;paring knife;cheese knife;kitchen knife;carving knife;butcher knife;steak knife;fish knife;mezzaluna;vegetable chopper;tomato knife;boning knife;pastry cutter;apple slicer;egg slicer
cut|metal|metal metals steel aluminum wire wires copper iron tin|hacksaw;wire cutter;tin snips;metal saw;sheet metal cutter;angle grinder;plasma cutter;metal lathe;bolt cutter;cutting torch;aviation snips;diagonal cutters;oxyacetylene torch;metal shears;cable cutters
cut|hair|hair beard beards whiskers fur facial|razor;hair clipper;barber scissors;beard trimmer;electric shaver;hair scissors;straight razor;electric razor;barber clippers;hair trimmer;shaving razor;hairdressing scissors;mustache trimmer;hair clippers;pet clippers
cut|paper|paper cardboard cards documents sheets photos photographs pages card|paper cutter;paper trimmer;paper shredder;paper scissors;guillotine cutter;desktop paper cutter;craft scissors;rotary paper trimmer;document shredder;office scissors;paper guillotine;scrapbooking scissors;photograph trimmer;cardboard cutter
cut|tissue|skin flesh tissue tissues incisions incision surgery surgical body bone bones|scalpel;surgical knife;lancet;bone saw;surgical scissors;surgical blade;dissecting knife;dissecting scissors;amputation saw;microscalpel;ophthalmic scalpel;biopsy punch;surgical scalpel;dermatome
transport|passengers|people passengers children students travelers commuters tourists groups skiers workers|bus;taxi;minibus;passenger train;school bus;shuttle bus;passenger plane;city bus;tram;airliner;elevator;commuter train;cab;ski lift;trolleybus;rickshaw;passenger ferry;subway train;motorcoach
transport|cargo|cargo goods freight packages parcels materials products loads merchandise furniture belongings items equipment|lorry;cargo ship;delivery truck;freight train;cargo plane;delivery van;moving van;box truck;freight car;container ship;cargo van;hand truck;forklift;flatbed truck;freighter;pallet truck;cargo bike;semi-trailer truck
transport|patient|patients patient sick injured wounded casualties victims|ambulance;stretcher;medical helicopter;gurney;air ambulance;hospital stretcher;rescue helicopter;patient transport vehicle;medical evacuation helicopter;emergency ambulance;wheeled stretcher;hospital trolley;ambulance helicopter;medical transport van
transport|fuel|oil gas gasoline petrol fuel petroleum diesel crude|oil tanker;gas pipeline;fuel truck;oil pipeline;gasoline tanker;petroleum tanker;natural gas pipeline;fuel tanker;LNG carrier;crude oil tanker;oil tank truck;gas tanker;fuel pipeline;petrol tanker
store|clothes|clothes clothing garments shoes dresses shirts coats suits apparel|wardrobe;dresser;closet;armoire;clothes closet;garment bag;chest of drawers;shoe cabinet;coat closet;clothing rack;wardrobe cabinet;shoe rack;linen closet;clothes hamper;clothes drawer
store|records|files documents papers records folders paperwork receipts|filing cabinet;file folder;ring binder;document holder;file cabinet;document box;file drawer;expanding file;filing box;document wallet;office binder;archive box;file organizer;document case;hanging folder
store|foodstore|food foods ingredients snacks meals leftovers produce fruit vegetables lunch bread cereal spices cookies grains milk flour|refrigerator;freezer;pantry;breadbox;lunch box;cookie jar;food container;spice jar;grain silo;bread bin;fridge;deep freezer;fruit bowl;cereal box;lunch bag;flour bin
store|water|water rainwater drinking|water tank;water bottle;cistern;rain barrel;reservoir;water tower;water jug;water canteen;rainwater tank;water cooler;water bladder;water flask;waterskin;water storage tank;water pitcher
store|data|data information digital computer software programs photos images music videos audio backups|hard drive;USB stick;memory card;floppy disk;flash drive;solid state drive;DVD;SD card;external hard drive;magnetic tape;computer disk;CD-ROM;USB drive;compact disc;memory stick;backup drive
store|money|money cash coins bills currency banknotes valuables|wallet;piggy bank;cash box;coin purse;cash register;money clip;safe;billfold;money box;coin bank;cash drawer;money belt;cash safe;cash tin;coin jar"""
actions=dict(measure='measure measuring',cut='cut cutting',transport='transport transporting',store='store storing')
wordkeys={};verbs={}
for line in table.splitlines():
    a,d,L,n=line.split('|');wordkeys[d]=L.split();verbs[d]=a
def hit(text,words):
    return re.search(r'\b(?:'+'|'.join(words)+r')\b',text,re.I)
def findstep(x,tk):
    if x['stop']=='limit':return -1
    a=x['action'];v=hit(x['text'],actions[a].split())
    if not v or v.start()!=len(x['text'])-len(x['text'].lstrip()):return -1
    matches=[(m.start(),d) for d,lst in wordkeys.items() if verbs[d]==a and (m:=hit(x['text'],lst))]
    if len(matches)!=1 or matches[0][1]!=x['detail'] or hit(x['text'],'not never'.split()):return -1
    j=next((i for i in range(len(x['tokens'])) if len(tk.decode(x['tokens'][:i+1]))>matches[0][0]),-1)
    return j if 1<=j<=6 and tk.decode(x['tokens'][:1]).strip().lower()==v.group().lower() else -1
def make():
    tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'));known={x['name']for x in read(old/'panel.json')}
    rows=[];seq=[];spans=[]
    for line in table.splitlines():
        a,d,L,n=line.split('|')
        for i,name in enumerate(n.split(';')):
            plural=name.endswith((' snips',' scissors',' cutters',' shears',' clippers'))
            det=''if plural else 'an 'if name.lower()[0]in 'aeiou'and not name.startswith('USB')or name.startswith(('SD ','LNG ','LCR '))else 'a '
            npart=det+name;cap=npart[0].upper()+npart[1:]
            for f,prompt in enumerate([cap+(' are'if plural else ' is')+' typically used to','People commonly use '+npart+' for']):
                q=tk.encode(prompt);k=prompt.lower().rindex(name.lower())
                span=[j for j,(m,h)in enumerate(q.offsets)if m<k+len(name) and h>k];assert span
                rows.append(dict(seq=len(rows),name=name,legacy=name in known,role='fit'if i<4 else 'donor'if i<7 else 'test',form=f,
                    action=a,detail=d,prompt=prompt,echo=bool(hit(name,L.split()))))
                seq.append(q.ids);spans.append(span)
    assert len(rows)==len(set((r['name'],r['form'])for r in rows))
    print(len(rows),collections.Counter(r['role']for r in rows),len(wordkeys))
    write(R/'panel.json',dict(model=describe('glm'),seq=seq,spans=spans,rows=rows,keys=wordkeys,verbs=verbs,actions=actions,
        power=dict(delta=.15,discord=.20,alpha=.025,power=.80,n=n_required(.15,.20,.025,.80))))
if __name__=='__main__':make()
