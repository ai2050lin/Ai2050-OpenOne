"""Fixed disjoint quartets. New English surface forms, no colour annotations."""
from p4692_panel import *
prior=B
B=P/'p4693'
frames=['Take the {} as an example.\nWhat color does it usually have? Answer:',
        'For the {} in its usual form, the typical color is']
groups={
'fish':'trout tuna salmon perch cod haddock catfish carp herring anchovy sardine mackerel halibut plaice flounder pike grouper marlin bass minnow snapper barracuda swordfish sturgeon guppy mahi tilapia haddock eel shark ray seahorse sunfish lionfish clownfish piranha',
'flower':'tulip orchid daisy poppy daffodil lily carnation peony sunflower jasmine magnolia hydrangea marigold chrysanthemum petunia buttercup gardenia dahlia hyacinth hibiscus pansy bluebell iris lotus geranium zinnia azalea foxglove clematis crocus camellia begonia freesia primrose snapdragon',
'spice':'cinnamon turmeric nutmeg paprika cumin saffron clove cardamom coriander oregano rosemary thyme sumac peppercorn mustard allspice fennel anise sage sesame mace chili cayenne wasabi tamarind tarragon mint bayleaf fenugreek chervil marjoram',
'food':'yogurt honey butter cream tofu pasta bread rice sugar oatmeal flour starch caramel jelly jam molasses cheese custard porridge popcorn marmalade mayonnaise ketchup hummus pudding mustard soup miso toffee fudge marshmallow nougat sorbet biscuit pancake cracker waffle doughnut croissant',
'stone':'onyx topaz turquoise amethyst aquamarine garnet malachite alabaster travertine hematite jasper lapis moonstone pearl peridot serpentine zircon tourmaline corundum beryl pyrite chalcedony azurite cornelian fluorite cinnabar garnet jadeite spinel citrine diorite andesite schist gneiss gypsum',
'tool':'hammer drill saw scissors wrench chisel axe spade shovel knife screwdriver nail screw bolt pliers pickaxe ruler torch ladder broom clamp chainsaw spanner crowbar scythe trowel mallet blade file rake hoe brush pitchfork',
'bird':'magpie starling bluebird blackbird cardinal oriole condor finch mallard kingfisher macaw kestrel ibis mockingbird wren thrush swift buzzard cockatoo macaw pheasant egret macaw nightingale warbler goldfinch woodpecker turtledove swallowtail kiwi grackle chickadee toucan jackdaw bunting goldcrest linnet wagtail parakeet osprey falcon hoopoe chick gosling duckling hen rooster budgie macaw kestrel emu sandpiper vulture pelican peahen puffin curlew ptarmigan guillemot teal',
'mammal':'puma cougar panther jaguar cheetah antelope koala badger meerkat leopard ferret gerbil weasel hyena beaver moose bison skunk mole chipmunk ape donkey lamb kitten puppy calf pony bull mare ram ewe stallion fawn cub foal piglet bulldog terrier spaniel collie poodle dachshund mastiff husky greyhound chihuahua lemur mink otter opossum porcupine capybara mongoose wombat caribou alpaca llama rhinoceros tapir anteater baboon gazelle jackal hare boar reindeer marmot',
'reptile':'snake lizard turtle tortoise alligator crocodile cobra viper iguana gecko python boa chameleon skink rattlesnake anaconda caiman adder mamba terrapin basilisk garter cobra krait chameleon',
'grain':'wheat barley rye oats maize millet quinoa sorghum buckwheat spelt bran semolina couscous flax farro amaranth grits hominy bulgur polenta',
'metal':'brass lead bronze aluminum mercury pewter steel titanium chromium tantalum radium plutonium uranium lithium potassium sodium calcium gallium manganese silicon bismuth zinc magnesium palladium iridium osmium niobium indium ruthenium vanadium barium cadmium strontium molybdenum germanium scandium cesium neodymium',
'textile':'felt suede fur tweed gauze lace corduroy brocade muslin flannel satin velvet canvas satin fleece leather taffeta chiffon organza cashmere yarn wool fabric scarf blanket towel curtain carpet rope string lace thread ribbon twine',
'house':'sofa cup table chair desk couch plate bowl lamp bed cabinet pillow mattress sofa mug spoon fork bottle bucket basket kettle teapot cushion vase mirror pot stove fridge sink napkin curtain wardrobe carpet duvet rug bookshelf dresser',
'nature':'snow ash sky grass lava mud soil dirt sand moss cloud ocean ice water foam frost soot wood rock stone fire smoke sea sunset sunrise rainbow fog storm glacier bark leaf petal moss clay lava waterfall flame lightning dust rain sunlight chalk sand dune mountain forest prairie meadow glacier',
'fruit':'pomelo nectarine citrus mandarin satsuma cantaloupe tangerine gooseberry jackfruit kumquat persimmon lychee papaya guava durian mangosteen cherimoya starfruit breadfruit rambutan longan loquat quince passionfruit currant dragonfruit acai plantain boysenberry elderberry mulberry clementine jujube tamarillo damson apricot citron yuzu sapodilla',
'produce':'rutabaga leek daikon parsnip eggplant beetroot celery courgette chickpea gourd yam turnip kohlrabi fennel artichoke watercress asparagus squash taro rhubarb endive cucumber shallot cilantro radish chard okra arugula chive broccoli capsicum scallion jalapeno habanero aubergine lentil kale mushroom truffle cabbage cauliflower pumpkin potato sprout',
}
def make():
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    toks=[Tokenizer.from_file(str(model/'tokenizer.json'))for model in [Q,G]]
    prior_words={r['word']for panel in ['known','new']for r in read(prior/f'qwen_{panel}.json')}
    excluded=prior_words|{'teal','lime','violet','tan','rose','kiwi','swallowtail','bluebell','bayleaf'}
    selected=[]
    rng=np.random.default_rng(4693)
    for group,pool in groups.items():
        buckets=collections.defaultdict(list)
        for word in sorted(set(pool.split())-excluded):
            if any(w in word for w in colors+['grey']):continue
            lengths=[len(tok.encode(' '+word,add_special_tokens=False).ids)for tok in toks]
            if lengths[0]==lengths[1] and lengths[0]<=3:buckets[lengths[0]].append(word)
        for length,candidates in sorted(buckets.items()):
            rng.shuffle(candidates)
            for offset in range(0,len(candidates)-3,4):
                words=candidates[offset:offset+4]
                selected.append(dict(group=group,width=length,words=words))
                excluded.update(words)
    print(len(selected),collections.Counter(s['group']for s in selected))
    write(B/'groups.json',selected)
    for tag,tok in zip(models,toks):
        rows=[]
        edges=[]
        for gi,quartet in enumerate(selected):
            for f,template in enumerate(frames):
                base=len(rows)
                for j,word in enumerate(quartet['words']):
                    r=encode(tok,template,word)
                    assert r['hi']-r['lo']==quartet['width'] and 2*r['hi']-r['lo']<=len(r['ids'])-4
                    rows.append(dict(r,frame=f,group=quartet['group'],quartet=gi,obj=4*gi+j))
                    edges.extend([[base+j,base+l]for l in range(4)if j!=l])
        print(tag,len(rows),len(edges),max(len(r['ids'])for r in rows))
        write(B/f'{tag}.json',dict(rows=rows,edges=edges))
if __name__=='__main__':make()
