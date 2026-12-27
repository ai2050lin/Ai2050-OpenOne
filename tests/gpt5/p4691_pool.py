"""Candidate English nouns. Descriptive material, no true colour label."""
from p4690_panel import *
previous=B
B=P/'p4691'
vocabulary={
'mammal': 'giraffe buffalo elephant lion zebra tiger camel horse pig bear panda goat sheep cow wolf rabbit dog cat deer moose elk bison leopard jaguar gorilla dolphin whale monkey beaver fox badger skunk raccoon walrus rhino seal otter squirrel bat kangaroo chimpanzee mongoose hedgehog koala donkey rat mouse cheetah weasel lynx hyena antelope gazelle hamster mole tapir porcupine beagle',
'bird': 'eagle robin duck swan crow raven goose falcon hawk owl pigeon dove pelican sparrow parrot penguin ostrich turkey crane heron puffin flamingo stork chicken peacock finch toucan vulture magpie canary condor gull macaw jay woodpecker hummingbird quail emu cockatoo kingfisher starling pheasant wren thrush albatross cormorant mallard osprey nightingale vulture ibis cock pheasant warbler swallow hen rooster partridge buzzard sparrow',
'invertebrate': 'ant butterfly beetle bee crab worm spider fly moth snail wasp lobster shrimp cricket tick mosquito grasshopper slug octopus squid jellyfish clam oyster prawn flea termite ladybug caterpillar scorpion cockroach dragonfly tarantula centipede millipede mantis cuttlefish mussel hornet silkworm earthworm leech barnacle starfish cicada locust weevil crayfish limpet aphid coral scallop larva grub bumblebee firefly',
'tree': 'oak pine maple cedar willow elm spruce birch fir poplar beech sycamore chestnut eucalyptus juniper alder larch palm cypress hawthorn holly walnut hazel linden sequoia acacia mahogany hickory baobab hemlock aspen bonsai laurel teak dogwood yew rowan sandalwood',
'fruit': 'apple pear lemon lime peach mango banana grape cherry plum strawberry watermelon apricot pineapple kiwi papaya coconut avocado blueberry raspberry fig date raisin melon grapefruit mulberry cranberry nectarine tangerine pomegranate persimmon lychee durian guava blackberry cantaloupe passionfruit kumquat jackfruit plantain prune rambutan tamarind clementine dragonfruit pomelo currant elderberry gooseberry olive quince satsuma mandarin',
'vegetable': 'carrot potato cabbage onion lettuce tomato celery turnip beet cucumber broccoli cauliflower spinach garlic radish pepper pea asparagus kale leek zucchini eggplant pumpkin corn squash bean yam okra artichoke parsnip scallion shallot lentil ginger endive chard rutabaga kohlrabi daikon sweetcorn fennel chicory watercress arugula basil parsley cilantro dill sprout capsicum chickpea horseradish',
'material': 'gold silver copper iron steel aluminum bronze brass lead zinc tin nickel platinum titanium mercury chrome diamond quartz ruby emerald sapphire coal marble granite chalk jade amber crystal opal concrete stone sand clay salt glass wool cotton leather wood paper plastic rubber silk cement gravel asphalt porcelain cardboard linen charcoal graphite ivory denim wax cork obsidian limestone sandstone slate sulfur zirconium chromium tungsten gypsum bauxite cobalt cadmium silicon nylon polyester terracotta basalt mica bismuth rhodium manganese pewter palladium flint talc magnesium tar plaster rayon velvet satin acrylic neoprene plywood fleece suede canvas latex silicone enamel fiberglass styrofoam parchment asbestos cellophane polystyrene styrene polyethylene raffia burlap taffeta terrycloth agate amethyst topaz dolomite asbestos resin paraffin alabaster polyester polycarbonate polyurethane quartzite',
'drink': 'coffee tea milk beer wine juice water soda champagne cola cider vodka lemonade espresso latte smoothie cocoa gin whiskey rum tequila bourbon ale lager cappuccino brandy stout porter cognac sake mead cocktail punch syrup kefir kombucha milkshake margarita martini mojito absinthe sherry vermouth schnapps matcha soda tonic broth liquor malt chai frappuccino ristretto cordial horchata cappuccino soju vodka chai brandy lassi juice smoothie kombucha limoncello kombucha pilsner ale soda seltzer sangria espresso gin tequila frappuccino macchiato decaf oolong cordial milkshake'}
def pool():
    items={}
    for cat,s in vocabulary.items():
        for word in s.split():
            if word in ['blossom','chrome','glass','lead','cock','date','gold','silver','amber','ruby','emerald','ivory','jade','lavender','lilac','peach','rose','chocolate','olive','syrup','broth','malt','raisin','prune','larva','grub','stout','porter','sake','jay','bat','seal','fly','tick','cricket','swallow','dove','kiwi','lime','punch']:continue
            if any(c in word for c in colors+['grey']):continue
            items[word]=cat
    return items
def catalog():
    tokenizers=[Tokenizer.from_file(str(path/'tokenizer.json'))for path in [Q,G]]
    values={}
    for word,cat in pool().items():
        ids=[]
        for tok in tokenizers:
            ids.append(tok.encode(' '+word,add_special_tokens=False).ids)
        if len(ids[0])==len(ids[1])<=3:values[word]=(cat,*ids)
    return values
if __name__=='__main__':
    cat=catalog()
    for group in vocabulary:
        print(group,collections.Counter(len(x)for c,x,y in cat.values()if c==group))
