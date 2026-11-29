"""Match object regions using geometry instead of assuming annotation IDs are interchangeable."""
from collections import Counter, defaultdict
from io import TextIOWrapper
from zipfile import ZipFile

from real_object_color_material import OUT as SOURCE, images


def overlap(a,b):
    x,y,w,h=a;xx,yy,ww,hh=b
    area=max(0,min(x+w,xx+ww)-max(x,xx))*max(0,min(y+h,yy+hh)-max(y,yy))
    union=w*h+ww*hh-area
    return area/union if union>0 else 0.0


def join(detail, vaw, boxes):
    by_image=defaultdict(dict);references=defaultdict(list)
    for r in detail:
        if r['source']=='VG' and r['shared_image']:
            by_image[r['image']][r['instance']]=r
    for s,records in vaw.items():
        for r in records:
            if r['image'] in by_image:references[r['image'],s].append(r)
    out=[]
    with ZipFile(SOURCE/'attributes.json.zip') as z, z.open('attributes.json') as fp, TextIOWrapper(fp,encoding='utf8') as f:
        for im in images(f):
            i=int(im['image_id'])
            if i not in by_image:continue
            geom=defaultdict(set)
            for obj in im['attributes']:
                k=obj['object_id']
                if k in by_image[i] and all(n in obj for n in ('x','y','w','h')):
                    geom[k].add(tuple(obj[n] for n in ('x','y','w','h')))
            edges=[]
            for k,rects in geom.items():
                if len(rects)!=1:continue
                a=by_image[i][k];rect=next(iter(rects))
                for ref in references[i,a['sense']]:
                    key=i,ref['instance']
                    if len(boxes[key])!=1:continue
                    other=next(iter(boxes[key]))
                    iou=overlap(rect,other)
                    if iou>=.90:edges.append((a,ref,iou))
            left=Counter(a['instance'] for a,b,v in edges);right=Counter(b['instance'] for a,b,v in edges)
            for a,b,v in edges:
                unique=left[a['instance']]==right[b['instance']]==1
                out.append(dict(image=i,sense=a['sense'],vg_object=a['instance'],vaw_instance=b['instance'],iou=v,
                    one_to_one=unique,vg_colour=a['colors'],positive=b['pos'],negative=b['neg']))
    return out
