"""P4802: direct facts only. English headwords plus complete named facts."""
from p4801_lock import *
prev81=R;R=P/'p4802';atlas=ROOT/'research/gpt5/native_atlas/p4802'
def out(tag):
    for k,h in read(R/tag/'done.json').items():assert sha(R/tag/k)==h,k
    return read(R/tag/'outputs.json')
def panel():
    check_write(P,10<<30);R.mkdir(exist_ok=True);assert not(R/'seal.json').exists()
    olddoc=read(prev81/'test.json');shared=olddoc['dictionary']['shared']
    units=[9562,12412,1409]+shared
    rows=[];seq=[];spans=[];hist=set()
    def add(kind,cat,name,label,form,prompt,span,source='new'):
        if prompt in hist:return
        assert label.lower() not in prompt.lower().split()
        hist.add(prompt);i=len(rows);en=TokenizerCache.encode(prompt)
        a=prompt.index(span);v=[j for j,(l,r)in enumerate(en.offsets)if l<a+len(span)and r>a]
        assert v and en.ids and len(en.ids)<60,(en.ids,prompt)
        seq.append(en.ids);spans.append(v)
        rows.append(dict(seq=i,kind=kind,cat=cat,name=name,label=label,word=label.lower().split()[0],form=form,prompt=prompt,source=source))
    def color(cat,name,y,source='new'):
        for j,t0 in enumerate(['The typical color of {w} is','What color is {w}?\nAnswer in one word:', 'Object: {w}\nColor:', 'Name: {w}\nUsual colour:', 'Typical color of {w}:\n', 'The usual colour of {w} is']):
            add('color',cat,name,y,j,t0.format(w=name),name,source)
    b=outputs('base');seen=set()
    for j in olddoc['eligible']:
        a=b[j]
        if a['form']>=13 or a['kind']!='fruit' or a['excluded']:continue
        key=a['family'],a['slot']
        if key in seen:continue
        if sum(x['name']==a['name']and x['slot']==a['slot']and x['label']==a['label']and eligible(x)for x in b)<2:continue
        seen.add(key);color('fruit','the '+a['slot']+' of '+a['name'],a['label'],j)
    facts="""fruit|red|a ripe strawberry;a ripe cranberry;a ripe raspberry;a ripe cherry;a ripe tomato;a ripe pomegranate
fruit|yellow|a ripe banana;a ripe lemon;a ripe pineapple;a ripe quince
fruit|green|an unripe banana;a lime;the rind of a watermelon;an avocado peel
fruit|orange|the flesh of a papaya;a ripe tangerine;a ripe apricot
fruit|white|the flesh of a coconut;the flesh of a lychee;the flesh of a pear
fruit|purple|a ripe plum;the skin of a mangosteen
food|white|table salt;granulated sugar;milk;plain yogurt;wheat flour;steamed rice;mozzarella cheese
food|yellow|butter;an egg yolk;mustard;corn kernels;saffron rice
food|red|ketchup;tomato paste;paprika;beet juice
food|green|spinach;lettuce;celery;broccoli;parsley;garden peas;wasabi;basil leaves
food|brown|milk chocolate;cocoa powder;roasted coffee beans;soy sauce;cinnamon powder
food|orange|a carrot;cheddar cheese;pumpkin soup
food|purple|an eggplant
animal|white|a polar bear;a swan;a snowy owl;a beluga whale;an arctic fox in winter;a sheep's wool
animal|yellow|a canary;a duckling;a chick
animal|red|a cardinal;a ladybug;a boiled lobster;a scarlet macaw
animal|green|a tree frog;a grasshopper;a praying mantis;a crocodile
animal|black|a raven;a crow;a panther;a gorilla;a bat
animal|brown|a grizzly bear;a beaver;a sparrow
animal|pink|a flamingo;a pig
animal|gray|an elephant;a rhinoceros;a koala
animal|orange|a tiger;a goldfish
nature|white|fresh snow;sea foam;a cumulus cloud;cotton;chalk;marble
nature|yellow|a sunflower;a daffodil;a dandelion;sulfur;gold
nature|green|fresh grass;moss;an emerald;jade;chlorophyll;pine needles;a fern
nature|red|a ruby;fresh blood;a poppy;a rose;Mars
nature|blue|a clear daytime sky;the ocean;a sapphire;a forget-me-not
nature|black|coal;charcoal;soot;obsidian
nature|purple|lavender;a violet;amethyst
nature|brown|tree bark;soil;wood;mud
artifact|white|a wedding dress;a lab coat;printer paper;a golf ball;a porcelain plate
artifact|red|a stop sign;a fire truck;a fire extinguisher;a London double-decker bus;a traffic light for stop
artifact|green|a traffic light for go;a US dollar bill;a billiard table
artifact|yellow|a US school bus;a New York taxi;a tennis ball;a warning triangle
artifact|black|a car tire;a chalkboard;a tuxedo;asphalt
artifact|blue|denim jeans;a recycling bin
artifact|orange|a traffic cone;a basketball;a life jacket"""
    for line in facts.splitlines():
        cat,y,words=line.split('|')
        for w in words.split(';'):color(cat,w,y)
    nouns="""fruit|a ripe strawberry;a ripe cranberry;a ripe raspberry;a ripe cherry;a ripe banana;a ripe lemon;a lime;a ripe pineapple
vegetable|spinach;lettuce;celery;broccoli;a carrot
bird|a raven;a crow;a sparrow;a canary;a flamingo;a swan;a snowy owl
mammal|a polar bear;a grizzly bear;a koala;an elephant;a beluga whale;a bat;a gorilla;a beaver
insect|a ladybug;a praying mantis;a grasshopper
flower|a sunflower;a daffodil;a rose;a violet;a poppy
metal|gold
mineral|sulfur
vehicle|a fire truck;a US school bus;a New York taxi
food|milk chocolate;butter;plain yogurt"""
    for line in nouns.splitlines():
        y,words=line.split('|')
        for w in words.split(';'):
            for j,pr in enumerate(['Object: {w}\nCategory:', 'What kind of thing is {w}?\nAnswer in one word:', 'In broad terms, {w} is a', 'Name: {w}\nGeneral category:']):
                add('category','category',w,y,j,pr.format(w=w),w)
    named="""White House|the official residence of the US president
White Sea|the inlet of the Barents Sea by Arkhangelsk
White Nile|the branch of the Nile passing through Juba
White Mountains|the mountain range containing Mount Washington in New Hampshire
White Sox|the American League baseball team based on the south side of Chicago
White Fang|the Jack London novel about a wolfdog in the Yukon
White Rabbit|the tardy rabbit in Alice in Wonderland
White Christmas|the Irving Berlin holiday song made famous by Bing Crosby
White Cliffs of Dover|the famous chalk cliffs overlooking the English Channel in Kent
White Star Line|the shipping company that operated the Titanic
White Sands|the New Mexico national park famous for gypsum dunes
Red Cross|the humanitarian organization founded by Henry Dunant
Red Sea|the sea between Egypt and Saudi Arabia
Red Square|the famous square beside the Kremlin
Red Army|the Soviet military force founded in 1918
Red Sox|the Major League Baseball team based in Boston
Red Planet|the common nickname for Mars
Red Bull|the energy drink brand co-founded by Dietrich Mateschitz
Red River|the river that flows through Hanoi
Red Crescent|the humanitarian emblem used in many Muslim countries
Red Wings|the NHL team based in Detroit
Red Fort|the Mughal fort in Old Delhi built by Shah Jahan
Green Bay|the Wisconsin city home to the Packers
Green Day|the punk band fronted by Billie Joe Armstrong
Green Lantern|the superhero identity of Hal Jordan
Green Mile|the Stephen King prison novel featuring John Coffey
Green Mountain State|the nickname for Vermont
Green Party|the political party associated with environmentalism
Green Revolution|the agricultural transformation associated with Norman Borlaug
Green Book|the 2018 film starring Viggo Mortensen and Mahershala Ali
Green Gables|the farm in Avonlea where Anne Shirley lives
Yellow River|the English name of Huang He
Yellow Sea|the sea between China and the Korean peninsula
Yellow Submarine|the Beatles animated film from 1968
Yellow Pages|the traditional telephone directory for businesses
Yellow Brick Road|the road Dorothy follows to the Emerald City
Black Sea|the sea between Turkey and Ukraine
Black Forest|the wooded mountain range in southwest Germany
Black Death|the plague pandemic that devastated medieval Europe
Black Friday|the shopping day after Thanksgiving
Black Panther|the superhero identity of T'Challa
Black Sabbath|the heavy metal band fronted by Ozzy Osbourne
Black Hole|the astronomical object with an event horizon
Black Hills|the mountain region containing Mount Rushmore
Blue Nile|the Nile tributary starting at Lake Tana
Blue Jays|the Major League Baseball team based in Toronto
Blue Whale|the largest animal on Earth
Blue Ridge Mountains|the Appalachian range home to Mount Mitchell
Blue Origin|the aerospace company founded by Jeff Bezos
Brown University|the Ivy League university in Providence
Pink Floyd|the rock band that recorded The Dark Side of the Moon
Purple Rain|the 1984 film starring Prince
Orange County|the California county containing Anaheim
orange|the citrus fruit used to make marmalade
green|the closely mown putting area on a golf course
green card|the common name for a US permanent resident card
green tea|the type of tea used to make matcha
black hole|a region of spacetime from which light cannot escape
black market|the term for an illegal trading market
white blood cells|the blood cells responsible for immune defense
red blood cells|the blood cells that transport oxygen
yellow fever|the mosquito-borne disease caused by a flavivirus and associated with jaundice
brown sugar|the type of sugar containing molasses
pink eye|the common name for conjunctivitis"""
    for line in named.splitlines():
        y,w=line.split('|')
        for j,pr in enumerate(['The name of {w} is the','What is {w} called?\nAnswer:', 'Description: {w}\nName:', 'The name of {w} is','What is {w} called?\nAnswer: The','Name of {w}:\n']):
            add('name','name',w,y,j,pr.format(w=w),w)
    print(len(rows),max(map(len,seq)),collections.Counter(a['kind']for a in rows))
    write(R/'panel.json',dict(seq=seq,rows=rows,spans=spans,codes=olddoc['codes'],units=units,model=olddoc['model'],need=n_required(.15,.25,.05,.8)))
    write(R/'seal.json',links([prev81/'final.json',src/'p4802_panel.py',src/'p4802_scan.py',R/'protocol.md',R/'panel.json']))
if __name__=='__main__':panel()
