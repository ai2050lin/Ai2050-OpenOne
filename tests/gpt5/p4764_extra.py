"""P4764 extension. New fixed families after Qwen natural pairing shortfall, without intervention-based selection."""
from p4764_panel import *
from p4764_match import match as main_match
mainR=R
R=mainR/'extension'
wordlist="""
accordion amplifier anvil arch armchair arrow awning axe backpack badge bag balloon banjo banner barrel basin basket bassoon bat bath battery bead beaker belt bench bicycle bin blanket blender blind blouse board boat bolt bookmark boot bottle bowl box bracelet brick briefcase broom brush bucket buckle bulb bumper button cabinet calculator calendar camera candle canoe cap cape carpet carriage cart case cassette castle chair chalk chandelier charger chessboard chip chopstick clock cloth coat comb compass computer cooler cork couch counter crane crate crayon cup curtain cushion dagger dart desk diary dice dish door drawer dress drill drum dryer dumbbell earring easel envelope eraser fan faucet fence file flag flashlight flute folder fork frame fridge frying pan glasses glove golf ball guitar hammer handbag hanger hat headset helmet hook horn hose jar jeep kettle keyboard kite knife ladder lamp lantern laptop lid lighter mailbox marker mask mat mattress medal microphone mirror mixer monitor motorcycle mug necklace needle notebook oven paddle paintbrush pan paper pen pencil piano picture pillow pipe pitcher plate plug pocket pot printer purse radio rake razor refrigerator ribbon ring rope ruler rug sailboat saucepan scarf scissors scooter screen screwdriver shelf shirt shoe shovel sign sink skateboard skirt sock sofa speaker spoon stool stove suitcase sunglasses sweater table telephone television tent tie toothbrush towel toy tractor tray truck umbrella vase violin wallet watch wheel window wrench zipper
abacus adapter airbrush alarm album anchor apron aquarium aquarium-scope arcade armband arrowhead ashtray astrolabe atlas automobile backboard backrest balance ball baluster bandana barbell barge barn barricade baseball bat basket bead bell beret bib billboard binder binoculars birdhouse blade blazer block blowtorch bobbin bobsled boiler bonnet book bookcase boomerang bow bowtie bowling-ball brooch broomstick brush bucket bunk bus butterdish cab cabin cable cage can canister canopy canteen canvas cardigan carousel carrier carton case catapult cauldron ceiling cellphone cello chain chalice chest chisel clamp clarinet clipboard cloak coaster coin collar column cone console corkscrew costume cot cover creamer crib crossbow crowbar cube cupboard cutlass cylinder decanter deck dial diamond diaper dictionary disk domino doormat doll dome doorknob drone drumstick duvet eggcup engine extinguisher eyepiece fan faucet feather felt figurine filter firetruck fishing-rod flask floor flowerpot fountain freezer funnel gate gauge gear globe goggles gong gramophone grenade grill grinder guard hammock handle harp harpsichord hatch helmet hinge hook hourglass house hydrant icebox igloo incense inkwell instrument iron jacket jersey jewel joystick jug kayak key keychain kiosk kneepad knob ladle lawnmower leaf leather lens lifeboat lighthouse locker lock locket locomotive loom luggage lute magnet magnifier mallet mantle maraca marble mast matchbox megaphone microscope mitten modem mop motor mount mouse mousepad muffin nail napkin net newspaper nightstand oar oboe ornament ottoman outlet overcoat package pad padlock paint pallet pants parachute parcel parka passport pedestal peg pendant phone photo piano pickaxe pin pinwheel plank planter plaque pliers pole postcard poster pouch powerbank projector propeller pulley pump puppet puzzle quilt racket radiator rake receipt recorder remote robot rock rocket roller roof rope rowboat saddle sail sandal satellite saucer saxophone scale scanner scoop seal seat sedan shade shampoo sheet shield shovel shutter sink ski sled slipper snowboard socket spatula sphere spool spray sprinkler stamp stapler statue steamer stethoscope stick stool stopwatch straw stroller submarine surfboard swing switch sword tablet tank teapot telescope thermometer thimble tile timer tire toaster toolbox torch towel train trampoline tree trophy trumpet trunk tube turbine turntable typewriter uniform van vase visor wagon wand wardrobe washer whistle wig windmill windshield wire wristband xylophone yacht yo-yo
anchor-chain bandage barometer barricade basin bathrobe bathtub bedspread bellows bench binocular blinds blueprint bookend bowler breadboard breadbox brief buttonhole caliper candlestick cartwheel cashbox chesspiece clocktower coaster coatroom coffee-pot comb compass connector cornet cot cradle crank cupboard curtain-rod cushion dartboard dishwasher dispenser doorbell drumkit dustpan easel eggtimer elevator embroidery engine-block espresso-machine eyeglasses fanblade firehose fishing-net flagpole flashlight flask fleece floorboard footstool fork fountain-pen garden-fork garbage-can gas-tank glovebox goblet gong hairbrush hairdryer handbag harmonica headband headlamp headphones helmet ice-tray inkpad jacket jug kettle keyring kneepad lampshade lenscap lifebuoy lightbulb lunchbox mailbox marionette matchstick measuring-cup medical-kit milk-bottle mirror mousepad napkin-holder necktie oilcan paint-can palm-tree paperclip passport-holder pen-cap picture-frame pillowcase pinball-machine plunger pocketknife postcard power-cord purse raincoat rainboot record-player rocking-chair roller-skate rubber-band sandbag scarecrow schoolbag seatbelt sewing-machine showerhead skateboard slipper snowball soap sponge suitcase sunglasses sweatshirt tankard tea-cup tennis-racket thread towel-rack toy-car traffic-cone train-car trumpet vacuum-cleaner wall-clock water-bottle watering-can wheelbarrow whistle window-frame wineglass wool-hat workbench wrapping-paper
"""
def panel():
    taken={r['name'].casefold()for r in read(P/'p4752'/'rows.json') if 'name'in r}
    taken.update(r['family'].casefold()for r in read(lastR/'rows.json'))
    taken.update(r['family'].split('/',1)[-1].casefold() for r in read(mainR/'rows.json'))
    names=sorted({name.replace('-',' ') for name in wordlist.split() if name!='aquarium-scope'}-taken)
    random.Random(4764).shuffle(names)
    count=min(len(names),320);assert count>=220
    print(len(names),count)
    rows=[];colors=['white','yellow','pink','blue']
    for i,name in enumerate(names[:count]):
        x=colors[i%4];y=colors[(i+1+i//4%3)%4]
        for rev in (False,True):
            for role,other in [('Object','Label'),('Label','Object')]:
                parts=[f'{role}: {x}.',f'{other}: {y}.']
                if rev:parts.reverse()
                line=f'Item: {name}. '+ ' '.join(parts)+f' {role} color:'
                rows.append(dict(text=line,family='new/'+name,task=role.lower(),answer=x,order=int(rev),lb=x if role=='Label'else y))
    R.mkdir(exist_ok=True)
    write(R/'rows.json',rows);doc=read(mainR/'qwen.json')
    tk=Tokenizer.from_file(str(MODELS['qwen']/'tokenizer.json'))
    seq=[tk.encode(r['text']).ids for r in rows]
    def answer(i,key):
        v=tk.encode(rows[i]['text']+' '+rows[i][key]).ids
        assert v[:-1]==seq[i];return v[-1]
    assert all(len(seq[i])==len(seq[i+1])and seq[i][-1]==seq[i+1][-1]for i in range(0,len(rows),2))
    doc.update(seq=seq,ref=[answer(i,'answer')for i in range(len(rows))],literal=[answer(i,'lb')for i in range(len(rows))],cols=[[seq[0][-1]]])
    write(R/'qwen.json',doc)
def match(rows,doc,top,prob):
    pairs=[]
    for i in range(0,len(rows),4):
        candidates=[]
        for a in [i,i+2]:
            b=a+1;x,y=doc['seq'][a],doc['seq'][b]
            gap=abs(float(prob[a])-float(prob[b]))
            if len(x)==len(y)and x[-1]==y[-1]and gap<=.05 and top[a]==top[b]:candidates.append((gap,a,b))
        if candidates:pairs.append(list(min(candidates)[1:]))
    return dict(pairs=dict(conflict=pairs),baselineAgreement=[])
if __name__=='__main__':
    if 'seal' in sys.argv:
        fs=[R/'qwen.json',R/'rows.json',R/'protocol.md',src/'p4764_extra.py',src/'p4764_extension_run.py',mainR/'seal.json',mainR/'verified.json']
        assert not(R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    else:panel()
