"""English prompts manually curated by working category, not an exclusive ontology."""
classes="""fruit apple pear peach lemon banana mango kiwi plum cherry grape apricot coconut avocado strawberry pineapple watermelon
vegetable carrot turnip spinach cabbage radish cucumber broccoli onion garlic eggplant celery lettuce potato asparagus cauliflower beet
flower rose daisy poppy lily tulip orchid iris lotus violet jasmine peony sunflower lavender daffodil pansy carnation
tree oak willow maple cedar birch pine spruce ash palm cypress elm poplar fir beech eucalyptus sycamore
mammal tiger lion zebra bear wolf fox deer rabbit cow horse goat dog cat mouse elephant giraffe
bird crow robin parrot eagle owl swan duck penguin flamingo pigeon sparrow peacock raven ostrich crane pelican
insect ant bee butterfly dragonfly cricket mosquito beetle moth grasshopper wasp termite ladybug flea cockroach cicada hornet
fish salmon tuna trout shark cod haddock eel carp herring pike perch mackerel bass sardine goldfish anchovy
reptile cobra rattlesnake python viper iguana gecko crocodile alligator tortoise chameleon lizard skink anaconda turtle caiman boa
mineral quartz diamond ruby sapphire emerald topaz jade graphite copper silver gold salt sulfur amber marble granite
landform mountain valley canyon hill island plateau cliff dune volcano ridge desert cave glacier peninsula beach plain
weather rain snow hail fog mist lightning thunder wind frost tornado hurricane blizzard rainbow cloud sleet drizzle
clothing shirt jacket skirt dress sweater sock hat coat scarf glove jeans vest blouse belt trousers shorts
footwear sneaker sandal slipper boot loafer clog moccasin high_heel flip_flop running_shoe work_boot ballet_shoe snow_boot hiking_shoe rain_boot oxford_shoe
furniture chair table sofa bed stool cabinet shelf desk couch bench wardrobe dresser bookcase cradle armchair nightstand
tool hammer saw drill wrench pliers screwdriver shovel pickaxe chisel axe file clamp rake scissors hoe trowel
vehicle car truck train bus taxi bicycle motorcycle scooter van tractor ambulance wagon tram subway trailer cart
vessel canoe yacht ferry submarine kayak sailboat barge tanker raft gondola speedboat schooner destroyer tugboat ship catamaran
aircraft airplane helicopter glider jet airship drone seaplane airliner biplane bomber monoplane fighter_jet hot_air_balloon blimp hang_glider cargo_plane
instrument piano guitar violin drum flute trumpet cello harp clarinet saxophone banjo accordion trombone oboe ukulele harmonica
building house school hospital church castle factory library tower stadium barn temple airport hotel museum warehouse prison
kitchenware spoon fork knife bowl cup plate mug pan pot kettle whisk ladle spatula colander tray teapot
electronics phone laptop tablet printer keyboard monitor camera radio microphone television router modem speaker calculator projector scanner
appliance refrigerator oven microwave toaster blender dishwasher freezer dryer fan heater vacuum_cleaner kettle_grill washing_machine mixer iron humidifier
stationery pencil pen notebook ruler eraser envelope stamp stapler paperclip marker folder binder crayon highlighter notepad pushpin
container jar box bucket barrel bottle can bag basket crate suitcase pouch chest backpack carton tub tin
fabric cotton silk wool linen denim velvet canvas nylon polyester satin lace leather felt fleece chiffon suede
drink water milk coffee tea lemonade cola beer wine juice cider soda cocoa whiskey espresso champagne smoothie
bakery bread cake cookie croissant muffin bagel pie waffle doughnut biscuit pancake brownie pretzel toast bun pastry
sport football tennis basketball baseball golf rugby volleyball hockey boxing swimming skiing cycling wrestling soccer badminton archery
body eye ear nose hand foot arm leg finger toe heart brain lung liver stomach tongue tooth
geometry circle square triangle rectangle cube sphere cone cylinder oval pyramid diamond_shape pentagon hexagon ellipse spiral octagon"""
def lexicon():
    items=[];seen=set()
    for row in classes.splitlines():
        c,*xs=row.split()
        assert len(xs)==16,(c,len(xs))
        for x in xs:
            x=x.replace('_',' ')
            assert x not in seen,x
            seen.add(x);items.append((c,x))
    return items
