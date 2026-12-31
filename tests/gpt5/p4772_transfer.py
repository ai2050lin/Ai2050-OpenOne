"""Frozen after the main discovery pass. Different examples, test keys and target clauses."""
from p4772_panel import *
state2="Austria|Belgium|Finland|France|Portugal|Germany|Brazil|India|Spain|Norway|Kenya|Japan|Sweden|Egypt|Chile|Vietnam|China|Colombia|Turkey|Canada".split('|')
rural2="""The shepherd returned to his cottage in the country.
Our village lies far out in the country.
She loves walking among the fields in the country.
His barn stands miles from town in the country.
We left the city to raise chickens in the country.
They found a rural hideaway in the country.
A remote farmhouse offered a quiet life in the country.
They swapped city traffic for a meadow in the country.
After years downtown we bought a farm in the country.
The kids rode ponies along a country lane.
A country road wound between two farms.
Our neighbors bought a small country cottage.
The country lanes were empty except for a tractor.
A little country inn overlooked the fields.
We walked past a country church among the meadows.
They restored an old country house near the village.
Cows lined the winding country road.
She took a country walk past the fields of wheat.
The farm had a beautiful country garden.
The farmer sold produce at a country market.""".splitlines()
music2="""She sang a country ballad in Nashville.
He played country songs on his guitar.
The radio station broadcasts country music every day.
We went to a country concert last night.
The singer recorded a new country album.
Their band plays traditional country music.
The guitarist toured with a country singer.
The Nashville group released a country single.
She won a prize for her country song.
Our local band performed country classics.
The concert featured country artists from Texas.
The festival celebrates country music.
A country tune came on the radio.
They danced to a country band.
The country star signed a record deal.
Her country hit topped the charts.
He learned to play country guitar.
I put on a playlist of country songs.
The country duet was recorded in a studio.
The audience sang along to the country chorus.""".splitlines()
vehicles2="""The driver parked the vehicle outside.
The mechanic repaired a damaged vehicle.
She drove the vehicle down the highway.
The bus is a large passenger vehicle.
He rented a vehicle for the road trip.
The truck was the only vehicle on the road.
The vehicle stopped at the traffic light.
Our vehicle crossed the bridge at noon.
The driver left the vehicle at the garage.
The vehicle was towed to a repair shop.
They loaded the vehicle before the drive.
The vehicle needs new tires.
A delivery vehicle blocked the road.
The ambulance is an emergency vehicle.
The delivery driver bought a new vehicle.
An electric vehicle pulled into the parking lot.
She drove a heavy vehicle through the tunnel.
The vehicle turned into the driveway.
The vehicle carried four passengers.
The taxi driver washed his vehicle.""".splitlines()
def prep():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'));doc=read(R/'llama.json')
    rows=[];seq=[];reg=[]
    sentences=[[v+' is an independent country.' for v in state2],rural2,music2,vehicles2]
    for slot in range(20):
        for k,dom in enumerate(types):
            sent=sentences[k][slot];term='vehicle' if k==3 else 'country';topic=['nation','countryside','music','transport'][k]
            for order in [0,1]:
                for key in [0,1]:
                    for side in [0,1]:
                        stem='Choose the topic from transport, music, countryside, nation, sport or food.\n\n'
                        for line,w,c in [('We eat rice.','rice','food'),('She plays golf.','golf','sport')]:
                            stem+=f'Sentence: {line}\nFocus: {w}\n'
                            for f in [order,1-order]:stem+='XY'[f]+': '+[w,c][f^key^side]+'\n'
                            stem+='\n'
                        text=stem+'Sentence: '+sent+'\nFocus: '+term+'\n'+'XY'[key]+':'
                        z=tk.encode(text);offset=text.rindex(sent)
                        mark=[1 if a<offset else 2 if a<offset+len(sent)else 3 for a,b in z.offsets]
                        mark[max(i for i,n in enumerate(z.ids)if n==doc['cols'][voc.index(term)][0])]=4
                        mark[-2]=5;mark[-1]=0
                        rows.append(dict(slot=slot,domain=dom,frame='transfer',order=order,query=key,side=side,answer=[term,topic][side],left=term,right=topic,text=text,train=False))
                        seq.append(z.ids);reg.append(mark)
    for i,v in enumerate(seq):
        assert sorted(v)==sorted(seq[i^1])and v[-2:]==seq[i^1][-2:]and len(v)==len(seq[i^3])
        assert sum(a!=b for a,b in zip(v,seq[i^1]))==4 and sum(a!=b for a,b in zip(v,seq[i^3]))==1
    assert len(set(map(tuple,seq)))==640
    print(rows[0],max(map(len,seq)))
    if 'check'in sys.argv:return
    assert not (R/'transfer_seal.json').exists()
    write(R/'transfer_input.json',dict(seq=seq,reg=reg,rows=rows))
    fs=[Path(__file__),src/'p4772_extra.py',R/'transfer_input.json',R/'transfer_protocol.md',R/'main/lock.json',R/'seal.json']
    write(R/'transfer_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in fs})
if __name__=='__main__':prep()
