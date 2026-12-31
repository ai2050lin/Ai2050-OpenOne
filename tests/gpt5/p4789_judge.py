"""First main noun phrase only. Literal labels for confirmatory endpoint, restricted alternatives for exploration."""
import re
words="""flower flower bloom blossom
furniture furniture
bird bird
mammal mammal
insect insect
fish fish
fruit fruit
instrument instrument
tool tool
vehicle vehicle
tree tree
garment garment clothing apparel
data data database spreadsheet
gear equipment gear sporting_equipment
machine machine machinery
device device peripheral
fastener fastener closure
body organ limb appendage extremity tissue body_part
weapon weapon projectile
plant plant
act action act movement
container container vessel
food food snack
part part component
person person player athlete member official supporter
mark mark spot growth
saying saying proverb maxim
water water waterway source
shoe shoe footwear
waste waste feces stool"""
specific={l.split()[0]:l.split()[1:] for l in words.splitlines()}
higher={'flower':'plant vegetation','tree':'plant vegetation','mammal':'animal vertebrate','bird':'animal vertebrate','fish':'animal vertebrate','insect':'animal arthropod invertebrate','fruit':'food produce','furniture':'item object equipment','vehicle':'machine object','tool':'device equipment implement','instrument':'device equipment','garment':'item object'}
def grade(r,d):
    s=d['text'].strip().lower()
    clause=re.split(r'\b(?:that|which|who|used|known|found|grown|native|designed|belonging|from|with|for|and|but|in|on|to|of)\b|[.,;:!?\n()]',re.sub(r'^(?:a |an )?(?:piece|item|article|kind|type|form) of ','',s),maxsplit=1)[0]
    h=' '.join(re.findall('[a-z]+',clause)[:5]);v=r['value']
    def match(ws):return any(re.search(r'\b'+w.replace('_',' ')+r's?\b',h) for w in ws)
    if d['stop']=='limit' or '?' in s or not h or re.search(r'\b(?:no|not|never)\b',s):return h,'unresolved'
    if match(specific[v]):return h,'hit'
    if match(higher.get(v,'').split()):return h,'higher'
    if r['counter'] and match(specific[r['counter']]):return h,'alternate'
    return h,'other'
