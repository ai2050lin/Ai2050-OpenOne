"""Link draft colour questions to independent published dorsal observations."""

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import re
import time
from xml.etree import ElementTree

import numpy as np

from audit_fleet_lockbox_material import AUDIT, SOURCE
from bird_multisource_inventory import local
from bird_multisource_scans import HEADER, WAVES
from bird_spectrum_rows import NS, column, rows, sheets, strings
from bird_workbook_schema import workbooks
from deploy.storage_policy import staging_file
from prepare_fleet_work_unit_approval import RESULT, checked_dir, read, save, sha


BIRD = RESULT/'bird_multisource_v1'
DORSAL = frozenset(('back','upper back','lower back','mantle','upperparts','upper parts','scapulars'))
ROW_START = re.compile(rb'<row\b[^>]*\br="(\d+)"[^>]*>')


def verified_shards(names):
    sources = read(BIRD/'source-files.json')
    measurement = {s['path']:s for s in read(BIRD/'measurement.json')['files']}
    issues = read(BIRD/'identity-exclusions.json')
    rejected = set(issues['species_or_sex_conflict']) | set(issues['same_curve_unassigned'])
    rejected.update(v for vals in issues['same_curve_different_vouchers'].values() for v in vals)
    links = defaultdict(list)
    seen = defaultdict(Counter)
    for src in sources:
        dataset = local(src)
        shard = BIRD/'shards'/(dataset.stem+'.jsonl.gz')
        if sha(shard) != measurement[src['path']]['digest']:
            raise ValueError('源数据索引哈希不一致：'+shard.name)
        with gzip.open(shard,'rt',encoding='utf8') as stream:
            for line in stream:
                x = json.loads(line)
                matched = {key for identity in (x[4],x[5]) for key in names.get(identity,())}
                if not matched:
                    continue
                patch = ' '.join(re.findall('[a-z]+',x[6].lower()))
                for key in matched:
                    seen[key][patch] += 1
                if (len(matched)!=1 or patch not in DORSAL or x[7] not in ('male','female') or not x[12]
                        or x[12] in rejected or not x[13]):
                    continue
                key = next(iter(matched))
                links[src['path']].append(dict(zip(HEADER,x,strict=True)) | {'item_id':key,'normalized_patch':patch})
    return sources, links, seen, measurement


def selected_ooxml_rows(workbook, sheet, targets, wave_columns):
    with workbook.open(sheet) as stream:
        header = stream.read(16384)
        sheet_tag = re.search(rb'<worksheet\b[^>]*>',header)[0]
        namespaces = b' '.join(re.findall(rb'xmlns(?::[\w.-]+)?="[^"]+"',sheet_tag))
        opening = b'<fragment '+namespaces+b'>'
        stream.seek(0)
        pending = b''
        remaining = set(targets)
        wavelengths = set(wave_columns)
        while remaining and (chunk := stream.read(2**20)):
            blocks = (pending+chunk).split(b'</row>')
            pending = blocks.pop()
            for block in blocks:
                match=ROW_START.search(block)
                if not match or (n:=int(match[1])) not in remaining:
                    continue
                remaining.remove(n)
                element=ElementTree.fromstring(opening+block[match.start():]+b'</row></fragment>')[0]
                values = {col:float(el.findtext(NS+'v')) for el in element.findall(NS+'c')
                          if (col:=column(el.attrib['r'])) in wavelengths}
                yield n,np.asarray([values[c] for c in wave_columns],dtype='<f8')
        if remaining:
            raise ValueError(f'源工作表缺 {len(remaining)} 条登记记录')


def reflectances(path, links):
    targets = defaultdict(dict)
    for row in links:
        targets[row['book'],row['sheet']][row['row']] = row
    for member, workbook in workbooks(path):
        shared = strings(workbook)
        for tab, sheet in sheets(workbook).items():
            chosen = targets.pop((member,tab),{})
            if not chosen:
                continue
            iterator = rows(workbook,sheet,shared)
            try:
                _, header = next((i,row) for i,row in iterator if i<=10 and '400' in row and '700' in row)
            finally:
                iterator.close()
            wave_columns = [header.index(str(w)) for w in WAVES]
            for n,curve in selected_ooxml_rows(workbook,sheet,chosen,wave_columns):
                row = chosen[n]
                curve[curve==0]=0
                if hashlib.sha256(curve.tobytes()).hexdigest()!=row['spectrum']:
                    raise ValueError(f'光谱原值哈希不一致：{member}/{tab}:{n}')
                yield row,curve
    if targets:
        raise ValueError('工作簿位置与索引不一致')


def d65_weights():
    with (SOURCE/'cie1931.csv').open(encoding='ascii') as stream:
        cmf = {int(w):list(map(float,values)) for w,*values in csv.reader(stream)}
    with (SOURCE/'d65.csv').open(encoding='ascii') as stream:
        light = {int(w):float(value) for w,value in csv.reader(stream)}
    weight = np.asarray([np.asarray(cmf[w])*light[w] for w in WAVES])
    weight[[0,-1]] *= .5
    return weight


def chromaticity(curve, weights):
    # Chromaticity is invariant to percent / fraction. Raw scale is retained.
    xyz = curve@weights
    return (xyz[:2]/xyz.sum()).tolist()


def photo_references():
    by_taxon = defaultdict(list)
    with gzip.open(BIRD/'case_results.jsonl.gz','rt',encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['mode']=='authority' and row['patch'] in DORSAL and row['hue']:
                by_taxon[row['taxon']].append(row)
    return by_taxon


def main():
    checked_dir(AUDIT,256*2**20,operation='独立羽色来源复核')
    audit = [r for r in read(AUDIT/'candidate-identity-audit.private.json') if r['lane']=='colour-memory']
    names = defaultdict(set)
    for row in audit:
        for name in row['scientific']:
            names[name].add(row['item_id'])
    started = time.monotonic()
    print('开始读取已核对的 BirdColorBase 原始索引',flush=True)
    sources, links, seen, measurement = verified_shards(names)
    weights = d65_weights()
    photo = photo_references()
    descriptions_path = AUDIT/'independent-descriptions.private.json'
    descriptions = {r['original_taxon']:r for r in read(descriptions_path)['items']}
    raw_by_case = defaultdict(list)
    spectra_path = AUDIT/'private-dorsal-spectra.jsonl.gz'
    with (staging_file(spectra_path) as stage, stage.open('wb') as dest,
          gzip.GzipFile(filename='', fileobj=dest, mode='wb', mtime=0) as compressed,
          io.TextIOWrapper(compressed,encoding='utf8',newline='\n') as output,
          (AUDIT/'feather-audit.log').open('w',encoding='utf8') as log):
        for ix,src in enumerate(sources,1):
            source_path = src['path']
            targets = links.get(source_path,[])
            if targets:
                workbook = local(src)
                if sha(workbook) != src['sha256']:
                    raise ValueError('源工作簿哈希不一致：'+workbook.name)
                for row,curve in reflectances(workbook,targets):
                    base = {k:row[k] for k in ('item_id','book','sheet','row','source','normalized_patch','sex','id','spectrum','angle','instrument')}
                    base.update(source_url=src['url'],source_sha256=src['sha256'],xy_D65_CIE1931=chromaticity(curve,weights),
                                dataset_range=[measurement[source_path]['low'],measurement[source_path]['high']])
                    raw_by_case[row['item_id']].append(base)
                    output.write(json.dumps(base|{'raw':curve.tolist()},ensure_ascii=False,allow_nan=False)+'\n')
            elapsed=time.monotonic()-started
            progress=f'{ix}/{len(sources)} {source_path.rsplit("/",1)[-1]} matched={len(targets)} elapsed={elapsed:.1f}s eta={elapsed*(len(sources)-ix)/ix:.1f}s'
            print(progress,flush=True)
            print(progress,file=log,flush=True)
            output.flush()
    reference = []
    for row in audit:
        key = row['item_id']
        by_patch = defaultdict(lambda:defaultdict(set))
        for v in raw_by_case[key]:
            by_patch[v['normalized_patch']][v['sex']].add(v['id'])
        patches = {part:{sex:len(ids) for sex,ids in sexes.items()} for part,sexes in by_patch.items()}
        both = sorted(part for part,sexes in patches.items() if min(sexes.get('male',0),sexes.get('female',0))>=2)
        photo_rows = [v for name in row['scientific'] for v in photo[name]]
        photo_labels = sorted({v['hue'] for v in photo_rows})
        back_label = next(iter(photo_labels)) if len(photo_labels)==1 and any(v['patch']=='back' for v in photo_rows) else None
        flag = 'both_sexes_on_same_patch' if both else 'some_named_dorsal_specimens' if patches else 'no_qualified_dorsal_specimen'
        description = descriptions.get(row['input_taxon'])
        reference.append({'item_id':key,'taxon':row['input_taxon'],'identity_status':row['status'],'measurement_status':flag,
                          'candidate_back_label':back_label,'photo_reference':photo_rows,'scanned_patches':dict(seen[key]),
                          'dorsal_counts':patches,'both_sexes_patches':both,
                          'spectral_rows':raw_by_case[key], 'independent_description':description,
                          'reason':'局部羽区光谱或照片色名须与全上体、季节和性别条件复核'})
    summary={'candidate_count':len(reference),'flag_counts':dict(Counter(r['measurement_status'] for r in reference)),
             'single_photo_back_label':sum(r['candidate_back_label'] is not None for r in reference),
             'both_sexes_and_photo_back':sum(r['candidate_back_label'] is not None and 'back' in r['both_sexes_patches'] for r in reference),
             'independent_description_count':sum(r['independent_description'] is not None for r in reference),
             'description_only_count':sum(not r['spectral_rows'] and r['independent_description'] is not None for r in reference),
             'candidates_with_independent_evidence':sum(bool(r['spectral_rows'] or r['photo_reference'] or r['independent_description']) for r in reference),
             'adult_primary_colour_candidates':sum(bool(r['independent_description'] and r['independent_description']['candidate_basic_colour']) for r in reference),
             'description_review_sha256':sha(descriptions_path),
             'qualified_scans':sum(len(r['spectral_rows']) for r in reference),
             'unique_vouchers':len({s['id'] for r in reference for s in r['spectral_rows']}),
             'archive_of_raw_sha256':sha(spectra_path),
             'source_cie_sha256':{name:sha(SOURCE/name) for name in ('cie1931.csv','d65.csv')},
             'wavelengths_nm':WAVES,'model_runs':0}
    save(AUDIT/'colour-reference-evidence.private.json',reference)
    save(AUDIT/'colour-reference-summary.json',summary)
    print(json.dumps(summary|{'wavelengths_nm':None},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
