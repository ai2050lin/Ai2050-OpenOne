"""Build label-free test quartets with no repeated whole names or within-group word pieces."""
from p4696_predict import P,B as history,prev,prior,train,ROOT,read,write,sha,check_write,colors,encode,Tokenizer,np,old
from research_models import MODELS,describe
import collections,sys,time
R=P/'p4697'
frames=['Here is the {}.\nWhat color would you expect to see? Answer:',
        'Think about the {}. In ordinary lighting its typical color would be']
fresh={
'condiments':'wasabi mayonnaise soy-sauce ketchup mustard pesto relish chutney hot-sauce cheese-sauce oyster-sauce barbecue-sauce fish-sauce pasta-sauce mustard-seed chili-powder garlic-powder paprika cumin turmeric cinnamon nutmeg horseradish soy-paste sea-salt chili-oil vegetable-oil sesame-oil balsamic-vinegar peppercorn saffron curry-paste ginger-powder syrup maple-syrup vanilla-extract tomato-paste',
'grains':'oats barley cornmeal popcorn rice-grain wheat-flour buckwheat millet rice-flour oat-flakes wild-rice pearl-barley wheat-bran corn-flour rye-flour uncooked-rice cooked-rice corn-kernel lentil chickpea kidney-bean coffee-ground walnut-shell almond-shell hazelnut peanut-butter cashew pine-nut sesame-seed flax-seed sunflower-seed pumpkin-seed',
'instrument':'violin cello viola saxophone piano trumpet clarinet flute trombone tuba banjo organ bassoon oboe harmonica ukulele accordion drum cymbal piano-key guitar-string brass-horn violin-string drum-stick wooden-flute electric-guitar guitar-body concert-piano grand-piano music-stand',
'marine':'manta-ray reef-shark sea-cucumber sea-horse angelfish swordfish catfish sunfish lionfish whale-shark bluefin-tuna salmon trout-fillet rainbow-trout cuttlefish scallop-shell starfish coral-reef dolphin-fin lobster-claw crab-shell fish-scale fish-skin shark-tooth whale-bone sea-urchin kelp sea-grass clownfish sea-anemone oyster-shell mussel-shell jellyfish-tentacle',
'medical':'bandage syringe capsule plaster tablet gauze cotton-ball cotton-swab rubber-glove face-mask oxygen-mask hospital-gown safety-goggle surgical-glove surgical-mask glass-vial blood-sample tooth-filling pill-bottle iodine-solution cough-syrup soap-bubble sticking-plaster plastic-syringe medical-tape dental-floss aspirin thermometer crutch wheelchair',
'craft':'cardstock modelling-clay chalk-dust candle-wax glue-stick glue-gun paint-tube colored-pencil oil-paint wax-crayon tracing-paper tissue-paper paper-towel tissue-box sketch-pad pencil-case ink-stain rubber-stamp glass-bead clay-pot silk-thread wooden-bead knitting-needle fabric-dye wrapping-paper ribbon button yarn twine tape string canvas cardboard scissors paint-roller chalk-stick',
'cosmetics':'shampoo conditioner mascara foundation powder concealer lipstick perfume soap-blister soap-foam face-powder hair-dye lip-gloss eye-shadow nail-polish hand-cream body-lotion shaving-cream hair-gel hair-spray soap-suds lipstick-tube bath-foam makeup-brush bath-sponge face-cream baby-powder sunscreen',
'electronics':'computer laptop tablet mouse-pad computer-screen power-switch power-cord plug socket speaker webcam microphone television keyboard-key monitor-screen camera-lens computer-case screen-glass circuit-board copper-cable light-switch power-plug charging-cable remote-control phone-screen tablet-screen display-panel metal-wire flash-drive printer-ink laptop-key battery-case',
'sports':'basketball tennis-ball baseball volleyball hockey-puck golf-ball soccer-ball football rugby-ball ping-pong-ball baseball-bat cricket-bat hockey-stick tennis-racket swimming-cap boxing-glove golf-club ski-pole running-track tennis-court football-field swimming-pool basketball-hoop baseball-cap skate-blade pool-table gym-mat fishing-rod bowling-ball dart-board',
'fuel':'diesel gasoline kerosene motor-oil engine-oil crude-oil wax candle flame gas-flame candle-flame wood-ash coal-dust burnt-wood charcoal-dust chimney-smoke fire-spark wood-smoke gas-smoke firewood coal-ash candle-smoke soot tar smoke-stack lighter-fluid fuel-tank hot-coal',
'weather':'fog-bank rain-drop snow-crystal storm-cloud misty-sky cloud-bank rain-water frozen-pond sea-ice falling-snow river-ice frozen-lake ice-block frost-crystal dewdrop hail-stone mountain-snow ice-cube fresh-snow clear-ice snow-cover snow-cap foggy-sky dust-cloud thunder-storm lightning-bolt rain-cloud smoke-cloud',
'architecture':'stone-bridge steel-beam roof-shingle window-sill house-roof street-light chimney-brick tile-floor marble-floor floor-board wooden-wall ceiling-tile door-frame brick-road stone-path garden-wall chimney-pot road-surface asphalt-road gravel-road concrete-bridge traffic-signal metal-fence road-cone warning-sign crosswalk road-marking concrete-pillar road-divider railing',
'jewelry':'wedding-ring gold-chain silver-ring wedding-band metal-ring pearl-necklace diamond-ring diamond-stone ruby-ring sapphire-ring emerald-ring silver-bracelet glass-ring copper-ring steel-chain iron-chain leather-strap watch-strap copper-bracelet watch-face pendant necklace bracelet earring cufflink necklace-chain wrist-watch gemstone crystal-ball',
'astronomy':'mars venus mercury saturn jupiter neptune uranus earth-surface solar-disc solar-flare moon-surface night-sky daytime-sky full-moon rising-sun setting-sun morning-sun distant-star shooting-star evening-star midday-sun sun-disk moon-dust lunar-rock comet-tail star-light planet-mars',
'packaging':'paper-carton milk-carton juice-carton egg-carton shopping-bag grocery-bag trash-bag tin-can soda-bottle water-bottle beer-bottle medicine-bottle plastic-cap glass-jar metal-lid plastic-wrap paper-wrapper food-wrapper aluminum-can glass-cup foam-cup cereal-box pizza-box match-box lunch-box paper-sack drink-can garbage-bag plastic-container wine-cork tea-bag',
'textile':'linen-cloth cotton-fiber wool-yarn denim-fabric leather-shoe denim-jeans winter-glove wool-sock silk-tie cotton-towel wedding-veil leather-coat running-shorts dress-shoe wool-coat lab-jacket silk-shirt chef-hat bath-robe nurse-uniform rain-jacket tennis-shoe shirt-button shoe-lace straw-hat neck-tie neck-scarf felt-hat winter-scarf leather-bag',
'farm':'chicken-egg egg-yolk egg-shell cow-milk goat-milk pig-ear cow-hide sheep-fleece duck-bill horse-mane horse-tail horse-hoof sheep-skin cat-paw dog-paw cat-nose rabbit-ear cow-horn goat-horn chicken-beak turkey-feather rooster-comb pony-tail pig-snout cow-tail bird-egg goose-egg duck-egg cow-hair goat-hair horse-hair',
'plantpart':'tree-sap oak-bark fir-needle maple-bark pine-wood cedar-wood spruce-needle cherry-blossom rose-leaf tulip-stem sunflower-stem lotus-leaf lily-leaf rose-thorn bamboo-stem cactus-spine grass-seed wheat-stalk flower-bulb seed-pod tree-bud plant-root moss-leaf dried-leaf palm-frond fern-frond plant-stem grass-leaf bamboo-shoot',
'fruitpart':'lemon-skin banana-skin grape-peel apple-skin peach-skin mango-skin melon-skin pear-skin plum-skin cherry-pit grape-seed lemon-seed apple-seed pear-seed peach-flesh mango-flesh melon-flesh avocado-flesh coconut-flesh banana-flesh lime-peel grapefruit-peel fruit-peel melon-seed watermelon-seed pineapple-skin avocado-peel coconut-milk orange-juice grape-juice',
'workshop':'drill-head saw-tooth steel-hammer tool-handle wrench-handle screw-head metal-screw steel-nut steel-bolt iron-bar iron-pipe copper-pipe wooden-plank plywood-sheet wood-chip wood-dust steel-wool brass-screw copper-nail steel-blade rubber-band rubber-hose safety-glasses work-boot safety-shoe hammer-handle glue-bottle steel-rod steel-plate sand-paper'}
def make():
    from p4696_panel import groups
    check_write(R,8<<30)
    assert not (R/'groups.json').exists()
    excluded={a['word']for f in [history,prev,train]for a in read(f/'qwen.json')['rows']}
    excluded.update(a['word'] for f in ['known','new'] for a in read(prior/f'qwen_{f}.json'))
    toks={k:Tokenizer.from_file(str(path/'tokenizer.json')) for k,path in MODELS.items()}
    rng=np.random.default_rng(4697)
    panels=[]
    for group,pool in list(fresh.items())+list(groups.items()):
        buckets=collections.defaultdict(list)
        for word in sorted(set(v.replace('-',' ')for v in pool.split())-excluded):
            if any(w in word for w in colors+['grey','carrot potato','teal','violet','lime','rose','tan']):continue
            ids=[tok.encode(' '+word,add_special_tokens=False).ids for tok in toks.values()]
            key=tuple(map(len,ids))
            if max(key)<=4:buckets[key].append((word,{(k,u) for k,row in enumerate(ids)for u in row}))
        for key,bag in sorted(buckets.items()):
            rng.shuffle(bag)
            while len(bag)>=4:
                selected=[];used=set()
                for word,ids in bag:
                    if used.isdisjoint(ids):
                        selected.append(word);used.update(ids)
                    if len(selected)==4:break
                if len(selected)<4:break
                panels.append(dict(group=group,new=group in fresh,width=key,words=selected))
                excluded.update(selected)
                bag=[v for v in bag if v[0]not in selected]
    assert len(panels)>=60
    write(R/'groups.json',panels)
    print(len(panels),sum(g['new']for g in panels),collections.Counter(g['group']for g in panels))
    for tag,tok in toks.items():
        rows=[];edges=[]
        for gi,quartet in enumerate(panels):
            for f,template in enumerate(frames):
                start=len(rows);seen=set()
                for j,word in enumerate(quartet['words']):
                    row=encode(tok,template,word)
                    ids=row['ids'][row['lo']:row['hi']]
                    assert seen.isdisjoint(ids) and 2*row['hi']-row['lo']<=len(row['ids'])-4
                    seen.update(ids)
                    rows.append(dict(row,frame=f,group=quartet['group'],quartet=gi,obj=4*gi+j))
                    edges.extend([[start+j,start+k]for k in range(4)if j!=k])
                assert len({(r['lo'],r['hi'],len(r['ids']))for r in rows[-4:]})==1
        cols=read(history/'llama.json')['colors']if tag=='llama' else read(P/'p4609'/f'{tag}.json')['colors']
        assert len(set(sum(cols,[])))==48
        print(tag,rows[0],len(rows),len(edges))
        write(R/f'{tag}.json',dict(rows=rows,edges=edges,colors=cols,model=describe(tag)))
if __name__=='__main__':make()
