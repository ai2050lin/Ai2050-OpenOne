"""Portable catalogue. Positive status is a model-behaviour gate, not human consensus."""
from p4653_geometry import *
def main():
    check_write(B,10<<20)
    q=read(B/'qualification.json')
    scores=[np.load(root(tag)/'y.npy')[:-2].reshape(-1,3,2,11)for tag in tags]
    blocks={i:b for b,g in enumerate(q['blocks'])for i in g};rows=[]
    dirs={o['a']:o for o in q['dirs']}
    for i,o in enumerate(q['items']):
        row=dict(id=i,en=o['names'][0],zh=o['names'][1],es=o['names'][2],human=colors[o['gold']],source=' / '.join(r['source']+' '+str(r['index'])for r in o['refs']),
            all12=int(o['full']),first6=int(o['first']),disjoint=int(o['clean']),block=blocks.get(i,''),asTarget=int(i in dirs),
            pairedWith=q['items'][dirs[i]['b']]['names'][0]if i in dirs else '',guard=q['items'][dirs[i]['c']]['names'][0]if i in dirs else '',strict=int(dirs[i]['strict'])if i in dirs else '')
        for tg,X in zip(tags,scores):
            z=X[i].reshape(6,11)
            for j,y in enumerate(z):
                prefix=tg+'_'+'en zh es'.split()[j//2]+str(j%2)
                row[prefix]=colors[y.argmax()]
                row[prefix+'_lead']=float(y[o['gold']]-np.delete(y,o['gold']).max())
            assert np.array_equal(X[i].argmax(-1)==o['gold'],o['passes'][tags.index(tg)])
        rows.append(row)
    csvfile('catalog.csv',rows)
    csvfile('qualified.csv',[r for r in rows if r['all12']and r['disjoint']])
    print(len(rows),sum(r['all12']and r['disjoint']for r in rows))
if __name__=='__main__':main()
