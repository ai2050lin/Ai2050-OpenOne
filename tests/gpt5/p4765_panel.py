from p4765_sources import *
from collections import Counter
syn="""large big
small tiny
quick fast
easy simple
hard difficult
start begin
end finish
buy purchase
help assist
choose select
close shut
reply answer
build construct
fix repair
ask inquire
need require
show display
safe secure
silent quiet
sick ill
happy glad
angry mad
strange odd
smart clever
sad unhappy
pretty beautiful
rich wealthy
kind nice
calm peaceful
strong powerful
dangerous risky
true correct
wrong incorrect
scared afraid
empty vacant
free available
near close
high tall
thin slim
old ancient
huge enormous
brave bold
modern current
bright brilliant
dark dim
cold chilly
warm hot
wet damp
dry arid
dirty filthy
clear obvious
lovely pretty
fair just
tired exhausted
wild untamed
funny amusing
bad terrible
good great
rare uncommon
common usual
normal typical
exact precise
basic fundamental
real actual
important significant
necessary essential
final last
next following
first initial
main primary
entire whole
different distinct
similar alike
possible feasible
legal lawful
alone solo
right correct
brief short
famous well-known
active busy
true genuine
deep profound
cheap inexpensive
false untrue
story tale
gift present
job work
street road
home house
film movie
picture image
photo photograph
child kid
father dad
mother mom
friend pal
car automobile
ship vessel
shop store
rock stone
center middle
idea concept
goal aim
plan strategy
issue problem
error mistake
price cost
rule regulation
law statute
chance opportunity
task assignment
danger risk
fear terror
joy happiness
pain suffering
power strength
speed velocity
test exam
teacher instructor
doctor physician
lawyer attorney
student pupil
enemy foe
leader chief
owner proprietor
winner champion
world globe
country nation
ocean sea
forest woods
earth soil
body form
part portion
group team
list catalog
type kind
point dot
line row
material substance
object item
method technique
system structure
book volume
number figure
amount quantity
language tongue
text passage
meaning sense
value worth
event occurrence
result outcome
news information
question query
response reply
trust confidence
thought idea
change alter
move shift
stop halt
talk speak
look see
watch observe
try attempt
use employ
leave depart
come arrive
go travel
get obtain
give provide
keep retain
lose misplace
send transmit
take grab
pick choose
make create
find discover
check verify
call phone
join connect
cut slice
mix blend
save rescue
raise lift
drop fall
push shove
pull drag
throw toss
hide conceal
clean wash
kill murder
love adore
hate dislike
want desire
understand comprehend
know understand
think believe
allow permit
reject refuse
accept receive
agree consent
support back
protect defend
control manage
win succeed
pay compensate
read study
write compose
explain clarify
learn study
teach instruct
remember recall
improve enhance
increase grow
reduce decrease
add include
remove delete
open unlock
destroy ruin
build make
return come
run sprint
laugh chuckle
cry weep
sit rest
eat consume
sleep rest
draw sketch
lead guide
tell inform
suggest propose
offer provide
wait pause
try test
avoid prevent
collect gather
live reside
die perish
place put
reach attain
send mail
search seek
wish hope
choose decide
answer respond
fall decline
continue proceed
happen occur
supply provide
help aid"""
def build():
    tk={k:Tokenizer.from_file(str(p/'tokenizer.json'))for k,p in MODELS.items()}
    seen=set();front=set()
    for folder in (old,lastR,previous):
        for r in read(folder/'rows.json'):
            if isinstance(r.get('source'),int):seen.add(r['source'])
            s=r['text'];s=s.get('qwen','')if isinstance(s,dict)else s
            front.add(' '.join(s.lower().split()[:5]))
    data=pq.read_table(mmlu,columns=['question','subject']).to_pylist()
    order=list(range(len(data)));random.Random(4765).shuffle(order)
    natural=[]
    for index in order:
        w=data[index]['question'].split();prefix=' '.join(w[:5]).lower()
        if index in seen or prefix in front or len(w)<8:continue
        for j in sorted([7,6,8,5],key=lambda j:w[j-1].lower() not in ('of','in','is','to','for','and','on','with','from','by','that','are')):
            if j>=len(w):continue
            x=' '.join(w[:j])
            if not re.fullmatch("[a-zA-Z0-9 ,'-]+",x)or not re.fullmatch('[A-Za-z]+',w[j]):continue
            if not all(len(t.encode(x).ids)<=12 and t.encode(x+' '+w[j]).ids[:len(t.encode(x).ids)]==t.encode(x).ids for t in tk.values()):continue
            natural.append(dict(task='natural',family=str(index),text=x,answer=w[j],source=index,subject=data[index]['subject']));front.add(prefix);break
        if len(natural)==3456:break
    print('natural',len(natural));assert len(natural)>=2000
    rows=natural.copy()
    colors='white blue red yellow green pink black purple'.split()
    for i in range(len(colors)):
        for j in range(len(colors)):
            if i==j:continue
            x,y=colors[i],colors[j]
            for obj in ['flag','wall','car','door']:
                for a,ans,other in [('original',x,y),('final',y,x)]:
                    rows.append(dict(task='color',family=f'{i}-{j}-{obj}',text=f'The {obj} changed from {x} to {y}. Its {a} color was',answer=ans,other=other,role=a,cluster=f'{i}-{j}'))
    samples=[];used=set()
    for line in syn.splitlines():
        a,b=line.split()
        if {a,b}&used or a in 'free high thin old warm dark fair modern active true cheap story friend body group point system book event power think know allow prevent pay read learn lose save earth come run return move'.split():continue
        if not all(len(t.encode('Answer: '+x).ids)==len(t.encode('Answer:').ids)+1 for t in tk.values()for x in (a,b)):continue
        samples.append((a,b));used.update([a,b])
    print('words',len(samples))
    assert len(samples)>=70
    for i,(a,b)in enumerate(samples):
        for f,end in enumerate(['Answer:','The answer is','The word is']):
            for rev in (0,1):
                x,y=(a,b)if not rev else (b,a)
                for role,ans,other in [('Copy',a,b),('Synonym',b,a)]:
                    cmd='Copy exactly'if role=='Copy'else 'Give synonym'
                    line=f'Word: {a}. Options: {x} / {y}. {cmd}. {end}'
                    rows.append(dict(task='word',family=a,text=line,answer=ans,other=other,role=role,frame=f,order=rev))
    assert len(set(r['text']for r in rows))==len(rows)
    write(R/'rows.json',rows)
    for k,t in tk.items():
        doc=read(previous/f'{k}.json');seq=[];refs=[];alts=[]
        for r in rows:
            ids=t.encode(r['text']).ids;seq.append(ids)
            def token(w):
                if not w:return -1
                v=t.encode(r['text']+' '+w).ids
                assert v[:len(ids)]==ids
                if r['task']!='natural':assert len(v)==len(ids)+1
                return v[len(ids)]
            refs.append(token(r['answer']));alts.append(token(r.get('other')))
        print(k,len(seq),max(map(len,seq)),Counter(len(seq[i])==len(seq[i+1])for i in range(len(natural)+448,len(rows),2)))
        doc.update(seq=seq,ref=refs,literal=alts,cols=[[seq[0][-1]]])
        write(R/f'{k}.json',doc)
if __name__=='__main__':build()
