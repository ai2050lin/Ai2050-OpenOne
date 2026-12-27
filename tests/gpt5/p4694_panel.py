from p4693_panel import *
train=B
B=P/'p4694'
frames=['Consider the {}.\nIn ordinary light its most typical color is','When you picture the {}, what color comes to mind? Answer:']
extra={
'fish':'trout bonito fluke sole sardine pollock tarpon stingray skate gar haddock seaweed plankton herring grouper pufferfish anchovies sardines tunafish flounder fish roe caviar carp goldfish minnow lamprey mahi',
'shellfish':'lobster crab shrimp shell conch oyster mussel scallop octopus squid prawn clam krill jellyfish coral sponge starfish seaweed snail barnacle abalone crayfish cuttlefish urchin',
'flower':'pansy pansies petunia zinnia primrose carnation lotus bluebells geranium azalea blossom iris poinsettia fuchsia gardenia heather freesia azalea holly lavender dandelion pansies marigolds daisies lilac chrysanthemum orchid snowdrop tulips lilies roses lupine snapdragon hyacinth buttercup',
'spice':'ginger honey anise horseradish cayenne sesame thyme coriander parsley basil nutmeg rosemary cardamom chives wasabi pepper dill sriracha pesto mustard curry cloves cumin peppercorn sage garlic cilantro mint cinnamon',
'food':'mayonnaise toast cheese oatmeal cereal cereal spaghetti noodles pudding porridge pancake syrup sausage steak gravy ham chicken bacon spinach omelet tofu paneer hummus porridge caramel cake cream jelly donut frosting pasta spaghetti bagel pizza muffin chips cracker toast popcorn bread soup butter biscuit chocolate licorice mousse tortilla breadstick wafer brioche vinegar syrup jam custard marmalade barley flour bun lard yolk albumen egg pasta crust meat salmon tripe brisket candy toffee nougat pancake pastry tortillas dumpling cheese curd candy caramel waffle glaze icing custard fondant fudge brownie cupcake biscuit cheesecake cookie omelette puree marshmallow yogurt yoghurt sauce custard ketchup relish margarine broth noodles lobster pie curd gum custard granola porridge tacos bagels spread cookies dough seasoning doughnut salami steak preserves marmite miso hamburger burger hotdog sandwich salad ravioli omelet mayonnaise molasses cheddar mozzarella gelatine',
'drink':'milk wine coffee tea cider water lemonade cola cocoa juice ale beer lager stout whisky vodka gin brandy bourbon rum syrup champagne tequila espresso soda latte smoothie milkshake punch malt vinegar porter',
'stone':'pebble ruby sapphire emerald jade amber sand sandstone granite slate marble quartz turquoise talc limestone clay concrete gravel opal obsidian coal basalt chalk alum sulfur salt chalk charcoal asphalt pumice graphite crystal diamond granite garnet emerald topaz mineral mica shale quartz sandstone cinnabar flint jewel jade sapphire ruby amethyst hematite gypsum bauxite chalkstone',
'tool':'spade pencil wrench compass screwdriver blade hammer drill pen scissors pliers shovel rake compass nail saw chisel tongs axe hatchet fork spoon cleaver razor hammer flashlight wrench crowbar pick drill tool file screw brush drill paintbrush spanner ladle spatula scissors chain padlock key bolt lock clamp lighter chisel eraser pen crayon chalk marker needle ruler tape cartridge battery socket cable pipe hose wheel hinge gear wire plunger shovel ladder',
'bird':'hawk crow parrot dove pigeon swan jay eagle owl gull turkey goose duck hen chicken rooster wren crane stork vulture starling puffin peacock robin sparrow falcon seagull pelican finch canary pigeon woodpecker cockatoo egret magpie duckling gull cardinal heron raven albatross condor osprey warbler swallow partridge tern bustard wagtail grouse ibis kiwi ostrich quail crane falcon thrush chick goose mallard pheasant flamingo macaw emu dodo turkey cuckoo dove drake',
'mammal':'goat boar lamb lion cat dog fox bear squirrel ferret seal wolf rabbit cheetah coyote moose otter sheep calf donkey mule mare pony gazelle mouse pig cow sloth lioness tiger orca hyena mink antelope deer beaver buffalo horse panda bison zebra camel elephant seal badger goat hound wolf giraffe bear lynx marten possum elk porpoise dolphin ape baboon gibbon monkey rhino hippopotamus raccoon skunk chimpanzee shrew terrier hamster mole rat kitten pup puppy donkey reindeer mouse leopard weasel ox llama husky penguin chinchilla fox bat stallion wildebeest koala gorilla porcupine kangaroo poodle meerkat panther lamb bull collie ram sheepdog dachshund tortoise rodent seal walrus otter jackal',
'bug':'ant bee spider wasp beetle hornet fly flea moth mantis cockroach cricket grasshopper louse ladybug butterfly termite centipede tarantula gnat mosquito bumblebee caterpillar grub earthworm dragonfly weevil locust scorpion worm aphid',
'grain':'oat corn rice barley rye wheat millet oats lentils sorghum flax beans peas bean lentil chickpeas cereals maize seed starch flour grain cereal semolina barley popcorn buckwheat',
'metal':'iron steel copper gold silver nickel aluminum aluminium bronze brass lead zinc cobalt tin magnesium tungsten barium sulfur chrome sodium potassium platinum lithium calcium radium mercury chromium uranium titanium palladium silicon iodine rust carbon graphite oxide',
'textile':'cotton shirt silk wool linen fabric felt yarn canvas velvet lace leather fur sweater gloves towel tweed cashmere blanket cotton scarf silk denim jeans sock hat cap coat jacket shirt collar dress tie shorts skirt ribbon vest cord string carpet trousers rope twine nylon woollen robe suit blouse curtains towels bedding suit bag underwear belt trousers boot shoe handbag shoes hat sweater jacket gown pants hoodie blanket cloak apron sandal skirt linen fleece khaki boot sash',
'house':'cup glass shelf chair couch sofa table stool mattress lamp candle wall ceiling floor carpet door roof window railing chimney tile bathtub sink mirror blanket pillow curtain pot pan rug bottle jar dish kettle knife spoon fork bowl mug cabinet desk bench fireplace kettle vase lamp book notebook paper pencil pen candle calendar bowl clock vase drawer refrigerator freezer plate teapot broom mop pillow sheet wallpaper curtain soap shampoo towel sponge brush toothpaste toothbrush bucket fence brick cement plaster glass tile mug board pot tub rubber plastic bowl container envelope basket cardboard tissue sponge chalk frame cup plate porcelain bathtub shower bath towel cushion floor sink clay cup curtain chandelier bin cupboard chair stool stove dish furniture fridge oven toilet door dresser key',
'nature':'sun moon sunrise cloud sea air ocean rain mist foam sky water flower snow mud rock soil stone twig wood log moss leaf sand fog lava ash oak smoke fire ice glacier dust sun sunlight lightning snowflake clay cliff earth meadow ocean brook creek pond lake desert valley rock stone rock dust gravel flame ocean wave sunset sky mountain hail forest river rain smoke shell feather seaweed puddle swamp shore beach coast forest vapor landscape meadow field pasture cloud sand river waterfall autumn ice ocean horizon rainbow mud star volcano mountain frost flame fog soot dune sea storm spark steam water salt saltwater charcoal pond ash snow smoke fog sun dusk planet comet lightning ember fireball aurora evening dawn hail horizon forest lagoon tidal sand lightning mist blaze fog',
'plant':'pine oak birch fir maple grass palm fern ivy spruce moss poplar elm ash willow bamboo holly juniper shrub cactus bush petal root stem branch needle flower blossom leaf acorn pinecone tree seedling vine foliage bark trunk straw hay twig clover cannabis weed lichen sage eucalyptus branch cherry olive walnut rose rice nettle tulip daisy algae mushroom twig seedling sunflower lily cedar birch hedge redwood cypress',
'fruit':'grape strawberry plum cranberry peach mango lemon apple fruit pineapple coconut cherry tomato pear raspberry fig banana melon lime guava citrus berry papaya grape pineapple melon kiwi watermelon raisin prune pumpkin olive date lychee apricot peach nectarine berries gooseberry currant grapes cherries pears peaches apples lemons figs strawberries tomatoes coconut plum walnut nuts peanut pistachio almond hazelnut cashew chestnut pecan macadamia tangerine avocado nut lentil apricot melon grapefruit pineapple quince mulberry durian passionfruit elderberry mangoes banana',
'produce':'peas cabbage spinach pickle celery carrot turnip bean corn maize beet potato cucumber broccoli yam onion garlic pepper chili lettuce cabbage radish avocado pea squash cauliflower mushroom leek asparagus pumpkin carrots tomato parsnip wheat pea parsley vegetables greens mushrooms rice beans spinach kale sprout chillies potatoes carrots nut peanut lettuce olives peanuts cabbage broccoli peppers seeds soy zucchini garlic onion artichoke turnips lentils rhubarb cabbage radish cucumber shallot lentil chickpea noodle bean onions cauliflower leek beetroot kale lettuce corn beets',
'body':'eye lip fingernail tooth blood bone skin hair feather beak tongue claw paw fin tail tusk shell fur mane hoof antler wing whisker horn nail teeth bone muscle tissue brain heart lung liver kidney ear tongue pupil iris vein eyelid cheek gums lip saliva',
'transport':'truck bus taxi train ship van plane boat bike bicycle car jet helicopter wagon coach limousine rocket tractor motorcycle skateboard vehicle motorbike ambulance engine airplane tram firetruck submarine scooter wheel tire road cab jeep truck tanker yacht runway pavement highway street',
}

groups={k:groups.get(k,'')+' '+v for k,v in extra.items()}
def make():
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    toks=[Tokenizer.from_file(str(model/'tokenizer.json'))for model in [Q,G]]
    prior_words={r['word']for panel in ['known','new']for r in read(prior/f'qwen_{panel}.json')}
    excluded={r["word"]for r in read(train/"qwen.json")["rows"]}|prior_words|{'teal','lime','violet','tan','rose','kiwi','swallowtail','bluebell','bayleaf'}
    selected=[]
    rng=np.random.default_rng(4694)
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
