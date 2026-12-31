"""Group names and acceptable answers are never supplied to GLM."""
from p4794_verify import *
from tools.power_analysis import n_required
# canonical term : lexical alternatives : first 4 discovery, next 4 donors, rest held recipients
table="""current|current;currents;amperage;amperes|ammeter;galvanometer;clamp meter;microammeter;digital ammeter;milliammeter;clamp ammeter;moving coil ammeter;analog ammeter;AC ammeter;DC ammeter;panel ammeter;electronic ammeter;electrodynamic ammeter;hot wire ammeter;tong tester;current meter
voltage|voltage;voltages;potential difference;potential differences;electromotive force|voltmeter;potentiometer;digital voltmeter;electrostatic voltmeter;analog voltmeter;millivoltmeter;electronic voltmeter;high impedance voltmeter;AC voltmeter;DC voltmeter;vacuum tube voltmeter;peak voltmeter;differential voltmeter;panel voltmeter;digital millivoltmeter;vector voltmeter
resistance|resistance;resistances|ohmmeter;megohmmeter;microohmmeter;Wheatstone bridge;digital ohmmeter;milliohmmeter;insulation tester;Kelvin bridge;analog ohmmeter;earth tester;low resistance ohmmeter;megger;digital megohmmeter;ground resistance tester;four wire ohmmeter
power|power;wattage;watts|wattmeter;power meter;dynamometer;RF wattmeter;digital wattmeter;electrodynamic wattmeter;watt meter;optical power meter;microwave wattmeter;analog wattmeter;AC wattmeter;DC wattmeter;laser power meter;three phase wattmeter;plug-in wattmeter;electronic wattmeter
time|time;duration;durations;intervals;interval|stopwatch;chronometer;hourglass;clock;timer;stop clock;kitchen timer;digital stopwatch;marine chronometer;atomic clock;wristwatch;pendulum clock;mechanical chronograph;chess clock;water clock;sundial;stop clock timer;electronic stopwatch
length|length;lengths;distance;distances;dimension;dimensions;width;diameter;depth;height;thickness|ruler;meter stick;yardstick;micrometer;tape measure;caliper;measuring tape;rangefinder;odometer;laser rangefinder;folding ruler;measuring wheel;vernier caliper;depth gauge;steel rule;digital caliper;optical rangefinder;trip meter;surveying chain;measuring rod
pressure|pressure;pressures|barometer;manometer;sphygmomanometer;tire gauge;aneroid barometer;mercury barometer;blood pressure monitor;air pressure gauge;barograph;digital manometer;tyre pressure gauge;vacuum gauge;tonometer;Bourdon gauge;digital barometer;altimeter;oil pressure gauge;blood pressure cuff;differential manometer;water pressure gauge;mechanical barometer;electronic barometer
temperature|temperature;temperatures|thermometer;pyrometer;thermocouple;thermistor;clinical thermometer;infrared thermometer;oven thermometer;weather thermometer;mercury thermometer;ear thermometer;digital thermometer;forehead thermometer;rectal thermometer;resistance thermometer;thermograph;room thermometer;meat thermometer;soil thermometer;aquarium thermometer;water thermometer;outdoor thermometer;air thermometer;candy thermometer;medical thermometer
speed|speed;speeds;velocity;velocities;rate of rotation;rpm|speedometer;anemometer;tachometer;radar gun;cup anemometer;digital speedometer;wind meter;laser tachometer;vane anemometer;hot wire anemometer;sonic anemometer;digital tachometer;Doppler radar;pitot tube;airspeed indicator;rotational speed sensor;handheld anemometer;radar speed gun;ultrasonic anemometer;cyclometer
mass|mass;weight;masses;weights|balance scale;kitchen scale;weighing scale;beam balance;digital scale;platform scale;bathroom scale;spring scale;analytical balance;postal scale;luggage scale;weighbridge;triple beam balance;laboratory balance;baby scale;crane scale;electronic balance;grocer's scale
volume|volume;volumes;capacity|graduated cylinder;measuring cup;burette;pipette;measuring spoon;volumetric flask;measuring jug;medicine cup;measuring cylinder;graduated pipette;liquid measuring cup;measuring glass;micropipette;volumetric pipette;jigger;gas meter;liquid measuring jug
humidity|humidity;moisture;moisture content;water vapor;water vapour|hygrometer;psychrometer;hygrograph;humidity sensor;digital hygrometer;sling psychrometer;hair hygrometer;dew point hygrometer;wet and dry bulb hygrometer;electronic hygrometer;soil moisture meter;thermohygrometer;capacitive hygrometer;analog hygrometer;moisture meter;whirling psychrometer"""
# These are near-domain controls. Do not equate weight with mass, length with thickness, or speed with velocity.
fine={'barometer':'air atmospheric atmosphere barometric','barograph':'air atmospheric atmosphere barometric','sphygmomanometer':'blood arterial','blood pressure':'blood arterial','tire':'tire tires tyre tyres','tyre':'tyre tyres tire tires','tonometer':'eye intraocular','oil pressure':'oil','water pressure':'water',
'medical thermometer':'body human patient','ear thermometer':'ear body','forehead thermometer':'forehead body','clinical thermometer':'body human patient','rectal thermometer':'rectal rectum body','room thermometer':'room ambient air','weather thermometer':'air ambient atmospheric','air thermometer':'air ambient atmospheric','oven thermometer':'oven ovens','meat thermometer':'meat food','soil thermometer':'soil ground','water thermometer':'water','aquarium thermometer':'water aquarium','outdoor thermometer':'air outdoor outside','candy thermometer':'candy sugar syrup',
'anemometer':'air wind airflow','wind meter':'air wind','airspeed indicator':'air aircraft','tachometer':'rotation rotating rotational shaft rpm angular','speedometer':'vehicle car','odometer':'vehicle traveled travelled','trip meter':'vehicle traveled travelled','AC ':'alternating AC','DC ':'direct DC','hygrometer':'air atmosphere atmospheric relative','psychrometer':'air atmospheric relative','soil moisture':'soil','baby scale':'baby babies infants','postal scale':'mail parcels packages letters','luggage scale':'luggage baggage'}
labels={d:a.split(';')for d,a,n in (l.split('|') for l in table.splitlines())}
def hit(text,words):
    return re.search(r'\b(?:'+'|'.join(sorted(words,key=len,reverse=True))+r')\b',text,re.I)
def offset(tokens,j,tk):
    return next((i for i in range(len(tokens))if len(tk.decode(tokens[:i+1]))>j),-1)
def assess(x,tk):
    z=x['text'];ls={d:q for d,w in labels.items()if (q:=hit(z,w))}
    want=x['detail'];a=ls.get(want);v=hit(z,x['fine'].split())if x['fine']else None
    category='limit' if x['stop']=='limit' else 'negated' if hit(z,['not','never']) else 'multiple' if len(ls)>1 else 'other' if ls and not a else 'absent' if not a else 'specific' if v else 'quantity'
    at=offset(x['tokens'],a.start(),tk)if a else -1
    return dict(category=category,at=at,term=a.group().lower() if a else '',qualifier=v.group().lower() if v else '',hits=list(ls))
def findstep(x,tk):
    x.update(assess(x,tk))
    return x['at'] if x['category'] in ('quantity','specific') and x['at']<=6 else -1
def make():
    verify(R/'verified.json')
    doc=read(old/'panel.json');known={r['name'] for r in doc['rows']}
    tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'));rows=[];seq=[];spans=[]
    for line in table.splitlines():
        d,_,n=line.split('|')
        for j,name in enumerate(n.split(';')):
            desc=next((fine[k] for k in sorted(fine,key=len,reverse=True) if k in name),'')
            det=('an 'if name[0].lower() in 'aeiou'else 'a ')+name
            cap=det[0].upper()+det[1:]
            for f,prompt in enumerate([cap+' measures','The physical quantity measured by '+det+' is',cap+' is typically used to measure',cap+' measures the']):
                q=tk.encode(prompt);k=prompt.lower().rindex(name.lower());span=[i for i,(l,h)in enumerate(q.offsets)if l<k+len(name)and h>k]
                assert span;seq.append(q.ids);spans.append(span)
                rows.append(dict(seq=len(rows),name=name,form=f,prompt=prompt,detail=d,fine=desc,role='fit' if j<4 else 'donor' if j<8 else 'test',echo=bool(hit(name,labels[d])),legacy=name in known))
    assert len(set(x['name']for x in rows))*4==len(rows)
    print(len(rows),collections.Counter(x['role']for x in rows),max(map(len,seq)))
    write(R/'panel.json',dict(rows=rows,seq=seq,spans=spans,model=describe('glm'),labels=labels,power=dict(delta=.15,pd=.2,power=.8,alpha=.025,required=n_required(.15,.2,.025,.8))))
if __name__=='__main__':make()
