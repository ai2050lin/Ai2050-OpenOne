"""Candidate association probes. Format is word, two cues, gloss and related distractor for either interpretation."""
new="""bowl soup cereal dish plate cricket sport throw pitch
boot hiking leather shoe sandal computer startup start load
brush paint canvas tool pencil forest shrubs plant bush
case court legal law trial luggage travel box bag
check bank payment money cash exam error test review
chest lungs ribs body back storage wood box trunk
coach horses railway vehicle wagon training game teacher trainer
column newspaper editorial article story building marble support pillar
current wire battery electricity voltage river ocean flow wave
deck ship sailor floor cabin cards poker pack hand
draft writing essay version copy wind window air breeze
drum band rhythm music guitar oil storage barrel tank
duck lake pond bird goose danger dodge avoid hide
fair judge rules equal just carnival rides event festival
figure chart paper image diagram math amount number digit
fork kitchen dinner tool spoon trail crossing split branch
frame painting portrait border edge movie video image shot
game tennis score sport match hunting forest animal deer
glass window mirror material metal juice wine cup mug
ground soil garden earth dirt circuit voltage connection wire
handle door grip part knob problem crisis manage solve
horn traffic car sound bell cow bull animal bone
joint knee elbow body wrist company venture shared team
kind species group type class gentle caring nice friendly
lap race track round turn sitting knees body legs
lead metal battery element copper team manager guide direct
line poetry verse text sentence crowd waiting queue row
log tree forest wood branch server record file history
mask face costume cover hat image pixels filter layer
mine coal gold site cave yours theirs ownership property
nail hammer wood metal screw finger toe body skin
net fishing catching tool hook income profit total sum
note song piano music sound message paper text letter
pad paper writing book journal tablet computer device screen
park trees picnic place garden car garage stop drive
patch garden grass area field software update fix change
pool water swimming place beach money shared fund account
pot kitchen cooking container pan poker betting money cash
press newspaper media news radio button switch push touch
race running speed competition game ethnicity ancestry group culture
scale fish skin plate shell map ratio size distance
screen movie display device monitor medical health test exam
sign road traffic symbol mark contract document write name
sink kitchen dishes bowl basin ocean ship fall drop
space galaxy stars universe planet empty available room area
spot skin stain mark dot travel meeting place location
stage theater concert platform floor growth process phase step
tie shirt suit clothing scarf score match draw result"""
# Replacements ensure target words are new to the previous ambiguous panel.
new=new.replace('coach horses railway vehicle wagon training game teacher trainer','channel television news station radio river water passage stream').replace('scale fish skin plate shell map ratio size distance','tape music recording audio record glue packing strip paper')
extra="""guava papaya melon blueberry
pumpkin squash artichoke leek
dahlia magnolia azalea hydrangea
redwood chestnut spruce_tree birch_tree
otter badger moose leopard
falcon hawk stork goose
moth_larva lacewing caterpillar bumblebee
halibut flounder marlin swordfish
alligator_snapping_turtle king_cobra sea_snake tree_lizard
obsidian amethyst calcite mica
archipelago gorge crater meadow
cyclone avalanche downpour breeze
suit cardigan pajamas swimsuit
platform_sandal hiking_boot ballet_flat running_trainer
ottoman loveseat cupboard nightstand_table
mallet crowbar hacksaw sandpaper
limousine jeep minivan sedan
lifeboat rowboat cargo_ship warship
airplane_glider helicopter_drone balloon_aircraft propeller_plane
xylophone viola piccolo mandolin
cathedral lighthouse cottage greenhouse
saucer chopsticks saucepan rolling_pin
webcam smartphone desktop_computer headphones
radiator dishwasher_machine food_processor electric_grill
sharpener ballpoint_pen tape_dispenser paper_sheet
vase flask drum_container briefcase
tweed burlap cashmere rayon
milkshake rum gin sparkling_water
tart cheesecake shortbread baguette
volleyball_game curling gymnastics fencing
thumb knee ankle elbow
prism rhombus trapezoid semicircle"""
