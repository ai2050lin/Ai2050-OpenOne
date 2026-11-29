"""Build a traceable atlas of photographed instances and human colour judgements."""
from collections import Counter, defaultdict
import csv
import gzip
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').exists())
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import file_sha

OUT = ROOT / 'tests/gpt5/result/real_object_color_atlas_v1'
COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
VG = 'https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/attributes.json.zip'
CODA = 'https://huggingface.co/datasets/corypaik/coda/tree/9f47e7ea19a1f969027a138c92e4e3a71b5537d3'
FRAMES = ('Think of the ordinary appearance of the following object in everyday life. Object: {noun}. Its most typical color is',
          'Imagine seeing an ordinary example of the object named here: {noun}. Viewed in ordinary daylight, its usual color is')


def images(stream):
    decoder = json.JSONDecoder()
    buffer = ''
    while True:
        chunk = stream.read(1 << 20)
        buffer += chunk
        pos = 0
        while pos < len(buffer):
            if buffer[pos] in ' \t\r\n,[]':
                pos += 1
                continue
            try:
                image, end = decoder.raw_decode(buffer, pos)
            except ValueError:
                if not chunk:
                    raise
                break
            yield image
            pos = end
        buffer = buffer[pos:]
        if not chunk:
            if buffer.strip():
                raise ValueError('Incomplete annotation file')
            break


def write_lines(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def build():
    checked_dir(OUT, 2 * 2**30, operation='真实物体颜色材料')
    source = OUT / 'attributes.json.zip'
    counts, names, image_counts = defaultdict(Counter), defaultdict(Counter), Counter()
    stats = Counter()
    image_ids = set()
    with ZipFile(source) as archive, archive.open('attributes.json') as raw, io.TextIOWrapper(raw, encoding='utf-8') as stream, (OUT/'photo-instances.tsv.gz').open('wb') as disk, gzip.GzipFile(filename='', mode='wb', fileobj=disk, mtime=0) as gz, io.TextIOWrapper(gz, encoding='utf-8', newline='') as table:
        writer = csv.writer(table, delimiter='\t', lineterminator='\n')
        writer.writerow(['image_id','object_id','synsets','name','basic_colors'])
        for image in images(stream):
            iid = image['image_id']
            if iid in image_ids:
                raise ValueError('Duplicate image ID')
            image_ids.add(iid)
            per_image = {}
            for obj in image['attributes']:
                oid = obj['object_id']
                row = per_image.setdefault(oid, (set(), set(), set()))
                row[0].update(obj.get('synsets', []))
                row[1].update(n.strip().lower() for n in obj.get('names', []) if n.strip())
                for attr in obj.get('attributes', []):
                    c = attr.strip().lower()
                    if c == 'grey':
                        c = 'gray'
                    if c in COLORS:
                        row[2].add(c)
            stats['instance_ids'] += len(per_image)
            observed = set()
            for oid, (senses, aliases, colors) in per_image.items():
                if not colors:
                    continue
                stats['color_instance_ids'] += 1
                stats['multicolor_instance_ids'] += int(len(colors)>1)
                writer.writerow([iid,oid,'|'.join(sorted(senses)),'|'.join(sorted(aliases)),'|'.join(sorted(colors))])
                if len(senses) != 1:
                    stats['missing_or_ambiguous_synset'] += 1
                    continue
                sense = next(iter(senses))
                observed.add(sense)
                for c in colors:
                    counts[sense][c] += 1 / len(colors)
                names[sense].update(aliases)
            image_counts.update(observed)
            if len(image_ids)%20000 == 0:
                print('Visual Genome images',len(image_ids),flush=True)
    stats['images'] = len(image_ids)
    classes = []
    for sense in sorted(counts):
        candidates = sorted(names[sense].items(),key=lambda kv:(-kv[1],kv[0]))
        noun = candidates[0][0] if candidates else sense.split('.')[0].replace('_',' ')
        num = round(sum(counts[sense].values()))
        classes.append(dict(source='VG',id=sense,noun=noun,images=image_counts[sense],instances=num,
                            label=[counts[sense][c]/num for c in COLORS],split='photo',group='photo'))
    write_lines(OUT/'photo-classes.jsonl',classes)
    objects = []
    used = set()
    for split in ['train','validation','test']:
        unique = {}
        for line in (OUT/f'coda-{split}.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            item = dict(source='CoDa',id=r['class_id'],noun=r['display_name'].lower(),label=r['label'],
                        group=['Single','Multi','Any'][r['object_group']],split=split)
            if unique.setdefault(item['id'],item) != item:
                raise ValueError('Inconsistent object labels')
        if used.intersection(unique):
            raise ValueError('Cross-split object identity')
        objects.extend(unique.values())
        used.update(unique)
    measured = [r for r in classes if r['images']>=25 and re.fullmatch(r"[a-z][a-z '-]{0,58}",r['noun'])]
    write_lines(OUT/'model-objects.jsonl',objects+measured)
    files = ['attributes.json.zip','coda-train.jsonl','coda-validation.jsonl','coda-test.jsonl',
             'photo-instances.tsv.gz','photo-classes.jsonl','model-objects.jsonl']
    summary = dict(stats, photo_synsets=len(classes),model_photo_synsets=len(measured),coda=len(objects),
                   model_distinct_noun_strings=len({r['noun'] for r in objects+measured}),
                   colors=COLORS,urls=[VG,CODA],files={f:file_sha(OUT/f) for f in files},
                   scope='Photographic annotations. Each object ID within an image counts once. Exact basic-color attributes only, gray/grey merged. Multi-colour objects split unit mass. Single identified synset required for class averages. Photographer and annotator selection affect frequencies.')
    save(OUT/'external-inventory.json',summary)
    print({k:v for k,v in summary.items() if isinstance(v,int)},flush=True)


if __name__ == '__main__':
    build()
