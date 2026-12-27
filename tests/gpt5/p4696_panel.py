from p4694_panel import *
prev=B
B=P/'p4696'
frames=['Look at the {}.\nWhich color is most typical of it? Answer:',
        'Imagine the {} in normal daylight. Its usual color would be']
groups={
'produce':'yam chicory scallion garden-pea collard squash acorn-squash butternut squash courgette zucchini aubergine bell-pepper artichoke cabbage carrot-potato cucumber gourd eggplant pumpkin spring-onion bean-sprout okra broccoli cauliflower parsnip horseradish watercress romaine celery-root celeriac leek bok-choy shallot cucumber-slice garlic-clove avocado-slice pumpkin-seed tomato-slice radish-slice onion-slice potato-skin cabbage-leaf lettuce-leaf carrot-slice squash-blossom basil-leaf mint-leaf',
'fruit':'durian carambola soursop plantain passionfruit breadfruit nectarine berry gooseberry lingonberry plum prune breadfruit grape grapefruit starfruit persimmon mandarin watermelon cantaloupe honeydew pineapple-slice apple-slice lemon-slice avocado-pit mango-slice lime-slice apple-peel banana-peel coconut-shell grape-skin lemon-peel orange-peel apricot-pit peach-pit pineapple-core melon-rind watermelon-rind pear-slice peach-slice',
'bakery':'baguette breadstick bread-roll bun cracker croissant brioche sourdough rye-bread cornbread toast buttered-toast pastry muffin bagel doughnut tart cupcake macaroon cheesecake biscuit wafer chocolate-chip cookie brownie fruitcake pie-crust pretzel gingerbread donut pancake tortilla bagel-crust sandwich-bread pita pizza-crust waffle scone bagel bread-crust flour',
'dessert':'frosting fudge cake icing jelly marshmallow ice-cream sorbet dessert candy cookie pie pastry custard pudding syrup chocolate mousse toffee nougat caramel cupcake honeycomb buttercream fondant truffle fruit-jelly candy-cane chewing-gum licorice mint sorbet gelato ice-pop popsicle jam jellybean lollipop sponge-cake sprinkles ice-cube',
'food':'lasagna spaghetti ravioli oatmeal porridge rice-cake noodles pizza crust tofu hummus cheese curry seaweed salad soup steak salami hotdog bacon sausages sausage egg-yolk egg-white cottage-cheese cheddar ham slice-of-bacon scrambled-egg chicken-breast beef patty pork lamb-chop fish-fillet salmon-fillet chicken-wing smoked-salmon grilled-cheese meatball steak ham-slice bacon-strip tortilla-chip potato-chip french-fry omelet pasta-sauce soy-sauce gravy miso broth ketchup butter mustard sardine curry-powder',
'beverage':'cappuccino hot-chocolate coffee-bean tea-leaf espresso cider vinegar beer juice lemonade cola soda chocolate-milk coffee milkshake latte mocha brandy gin syrup whisky rum milk fruit-juice grape-juice apple-juice lemon-juice pineapple-juice tomato-juice ginger-ale iced-coffee iced-tea wine-glass sparkling-water tap-water coconut-water drinking-water',
'bird':'woodpecker kingfisher dove crane pheasant robin parrot hummingbird lark pelican parakeet emu partridge seagull gull osprey tern swan crow heron owl stork penguin puffin canary sparrow magpie falcon toucan ostrich vulture rooster jay duck pigeon eagle chickadee raven wren duckling cardinal flamingo sparrowhawk swan-feather parrot-feather eagle-feather crow-feather peacock-feather goose-feather duck-feather chicken-feather pigeon-feather',
'animals':'alpaca orangutan gorilla grizzly grizzly-bear polar-bear giant-panda panda-bear sea-lion mountain-lion sea-otter house-cat snow-leopard arctic-fox guinea-pig fruit-bat field-mouse prairie-dog wild-boar water-buffalo howler-monkey sheepdog terrier bulldog dachshund mastiff wolf pup fawn foal cub goat-kid lamb kitten beaver badger hedgehog marmot moose squirrel chipmunk ferret otter raccoon hare fox yak mule llama stallion pony goat donkey wolf-cub lion-cub tiger-cub bear-cub cat-fur fox-fur dog-fur bear-fur sheep-wool rabbit-fur wolf-fur',
'water':'seashell coral reef pebble rock seabed sandbank iceberg ocean-water sea-water freshwater seawater pond-water lake-water river-water sea-foam tidal-pool waterfall puddle raindrop droplet water-drop ice-sheet snowball snowflake hailstone frost icicle glacier snowdrift iceberg snowbank snowfield lakefront shoreline shoreline beach-sand wet-sand dry-sand wet-mud dry-mud clay-soil topsoil riverbed sand-dune desert-sand',
'sky':'sunrise sunset dawn dusk starlight sunlight horizon moonlight evening cloud mist sun night daybreak twilight sky fog lightning sunset-sky evening-sky morning-sky night-sky noon-sky clear-sky rain-cloud storm-cloud thundercloud cumulus smoke plume rainbow sunbeam shadow sun-ray full-moon crescent-moon shooting-star star galaxy earth planet moon asteroid meteor sunspot nebula crater solar-flare',
'tree':'birch maple elm pine spruce oak cedar juniper ash walnut olive poplar palm willow fir tree pine-tree maple-tree oak-tree lemon-tree orange-tree apple-tree palm-tree cherry-tree fir-tree banana-tree pine-needle pine-cone pine-bark tree-bark tree-trunk tree-root tree-branch oak-leaf maple-leaf autumn-leaf birch-leaf palm-leaf tea-leaf grass-blade grass-stem bamboo-leaf clover-leaf pine-leaf fern-leaf fallen-leaf eucalyptus-leaf',
'flower':'rosebud flower-bud flower-petal rose-petal lily-petal tulip-petal poppy-petal daisy-petal sunflower-petal lotus-petal flower-stem flower-head pollen dandelion daisy iris lilac narcissus primrose carnation pansy lavender marigold bluebell chrysanthemum blossom apple-blossom cherry-blossom peach-blossom violet orchid daffodil blossom bud tulip bulb hyacinth hibiscus',
'kitchen':'mug spoon spatula ladle skillet kettle knife fork pot plate bowl tray pan saucepan cutting-board frying-pan coffee-pot teacup tea-pot coffee-cup tea-cup milk-bottle soda-can glass-bottle wine-bottle jam-jar salt-shaker pepper-mill mixing-bowl salad-bowl soup-bowl pie-plate dinner-plate bread-knife butter-knife can-opener kitchen-sink kitchen-towel dishcloth sponge dishwashing-liquid soap-bar toothbrush toothpaste-tube bathtub bath-towel',
'cloth':'denim wool cotton silk flannel lace nylon satin rayon velvet linen tweed leather fur corduroy wool-sweater cotton-shirt leather-jacket denim-jacket silk-scarf leather-belt cotton-fabric linen-shirt leather-boot running-shoe dress-shirt wool-hat winter-coat wedding-dress lab-coat raincoat swimsuit bikini uniform tuxedo scarf sock skirt slippers pajamas gloves sneakers trouser coat dress boots garment',
'minerals':'shale chalk slate pebble flint ruby hematite bauxite ore graphite diamond sapphire emerald amethyst coal marble granite quartz crystal jade steel silver platinum copper zinc nickel iron lead oxide bronze charcoal limestone sandstone clay rust obsidian piece-of-coal marble-tile clay-brick stone-wall concrete-wall brick-wall iron-ore copper-ore gold-ore silver-ore iron-nail steel-nail copper-wire steel-wire silver-coin gold-coin brass-key steel-plate aluminum-foil tin-foil',
'building':'ceiling tile kitchen bathroom window floor roof sidewalk pavement carpet brick roof-tile window-frame window-pane doorknob door-handle front-door wooden-door garage-door concrete-floor bathroom-tile bathroom-floor carpet-fiber chalkboard blackboard wall-paint wooden-floor floor-tile street-lamp traffic-sign stop-sign road-sign street-sign traffic-cone fire-hydrant fire-extinguisher safety-vest caution-tape mailbox fence-post garden-fence wooden-fence brick-house wooden-house',
'office':'printer keyboard mouse monitor stapler crayon pencil eraser pen paper clipboard book folder highlighter chalk ruler desk notebook chalkboard cardboard paperclip envelope stamp ink inkpad ink-bottle ink-cartridge ballpoint-pen fountain-pen pencil-lead pencil-tip paper-sheet paper-bag paper-cup paper-towel paper-clip paper-box index-card credit-card postcard greeting-card book-cover cardboard-box plastic-bag plastic-bottle rubber-band drawing-pin sticky-note binder marker',
'tools':'wrench hammer drill ladder saw rake nail bolt screwdriver scissors toolbox shovel pliers screw nut drill-bit saw-blade hammer-head wooden-handle knife-blade razor-blade pocket-knife garden-hose garden-shovel rubber-hose paintbrush hand-saw screwdriver-handle flashlight battery lightbulb light-bulb electric-wire extension-cord safety-helmet hard-hat tool-belt power-drill lawn-mower wheelbarrow brush vacuum-cleaner',
'transport':'bicycle plane bus train sedan jet car tyre truck race-car sports-car police-car school-bus fire-engine fire-truck pickup-truck delivery-truck garbage-truck taxi-cab cargo-ship sailboat ferry airplane airport runway asphalt road train-track railway-track car-door car-tire steering-wheel bicycle-tire brake-light headlight tail-light traffic-light license-plate taxi motorbike ship airplane-wing train-car boat-hull',
'body':'lip eyelash eyelid freckle fingernail toenail pupil iris cheek nail tooth gum tongue heart liver brain bone blood wound skin hair eyebrow fur feather elbow tendon saliva muscle nostril ear tooth-enamel eye-tooth canine-tooth human-hair human-skin human-blood human-brain human-heart human-eye eye-pupil eye-lens cat-eye dog-nose pig-skin chicken-skin eggshell egg-shell'
}

def make():
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    toks=[Tokenizer.from_file(str(model/'tokenizer.json'))for model in [Q,G]]
    prior_words={r['word']for panel in ['known','new']for r in read(prior/f'qwen_{panel}.json')}
    excluded={r["word"]for r in read(prev/"qwen.json")["rows"]}|{r["word"]for r in read(train/"qwen.json")["rows"]}|prior_words|{'teal','lime','violet','tan','rose','kiwi','swallowtail','bluebell','bayleaf'}
    excluded.add('carrot potato')
    selected=[]
    rng=np.random.default_rng(4696)
    for group,pool in groups.items():
        buckets=collections.defaultdict(list)
        for word in sorted(set((s.replace('-',' ') for s in pool.split()))-excluded):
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
