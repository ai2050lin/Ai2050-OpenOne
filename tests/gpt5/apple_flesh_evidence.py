"""Independently check the published value lists and accession-level flesh observations."""
from collections import Counter, defaultdict
from hashlib import sha256
from html import unescape
import re
from apple_flesh_consistency import label, reconcile
from apple_flesh_fetch import D, TMP, read, save
from apple_flesh_tables import clean, page


def matching_count(colours):
    n = sum(colours.values())
    return min(n // 2, n - max(colours.values(), default=0))


def verify():
    reconcile()
    source = read(D/'acquisitions.json')
    for key, row in source.items():
        if row.get('sha'):
            assert sha256((TMP/(key + '.bin')).read_bytes()).hexdigest() == row['sha']
    base = read(D/'us-accessions.json')
    uk = read(D/'uk-accessions.json')
    stable = read(D/'us-stability.json')
    book = read(D/'us-codebook.json')
    members = {}
    crosscodes = defaultdict(set)
    for code, meta in book.items():
        key = label(code)
        buf = (TMP/(key + '.bin')).read_text('utf8', errors='replace')
        # The linked accession ID is distinct from the numeric cell read by the DOM parser.
        ids = re.findall(r'<a\s+href="accessiondetail(?:\.aspx)?\?id=(\d+)"', buf, re.I)
        unique = sorted(set(ids))
        assert len(unique) == meta['count']
        members[code] = dict(accessions=unique, raw_rows=len(ids), source=source[key]['final'], sha=source[key]['sha'])
        for num in unique:
            crosscodes[num].add(code)
    assert all(sorted(crosscodes[i]) == vals['codes'] and vals['coverage_complete'] for i, vals in stable.items())
    acquired = defaultdict(set)
    for key in source:
        if not key.startswith('uk-list-'):
            continue
        data = unescape((TMP/(key + '.bin')).read_text('utf8', errors='replace'))
        acquired[key.split('-')[2].title()].update(re.findall(r'href=["\']full2\.php\?[^"\']*?acc4=(\d+)[^"\']*["\']', data, re.I))
    for hue, row in read(D/'uk-list-coverage.json').items():
        assert len(acquired[hue]) == row['expected'] and acquired[hue] == {k for k,v in uk.items() if hue in v['classes']}
    save(D/'source-members.json', members)
    cards = {}
    for num in read(D/'us-card-selection.json'):
        key = 'us-canonical-' + num
        if not (TMP/(key+'.bin')).is_file():
            key = 'us-acc-' + num
        p = page(key)
        records=[]
        for row in p.xpath("//table[@id='MainContent_ctrlObservation_gvPhen']//tr[td]"):
            a = [clean(x) for x in row.xpath('td')]
            if len(a) == 8 and a[1] == 'FRUIT FLESH COLOR':
                records.append(dict(code=a[3].split(' - ')[0], value=a[3], study=a[5], inventory=a[6] or None, sample_n=a[4] or None))
        assert records and set(r['code'] for r in records) == crosscodes[num]
        cards[num]=dict(name=base[num]['name'],accession=base[num]['accession'],url=source[key]['final'],sha=source[key]['sha'],observations=records)
    save(D/'us-card-facts.json',cards)
    edges = read(D/'exact-name-links.json')
    ukcards=read(D/'card-facts.json')
    exact_hues = {'White':'white'}
    shade_hues = dict(exact_hues, Greenish='green', Pinkish='pink', Yellowish='yellow')
    def agree(mapping, check_all):
        counts=Counter()
        for e in edges:
            if check_all and len(crosscodes[e['us']]) != 1:
                continue
            if len(e['us_hues']) == len(e['uk_labels']) == 1 and mapping.get(e['uk_labels'][0]) == e['us_hues'][0]:
                counts[e['us_hues'][0]] += 1
        return dict(counts)
    assert len({e['us'] for e in edges}) == len({e['uk'] for e in edges}) == len(edges)
    diagnostic = agree(shade_hues, False)
    screened = agree(shade_hues, True)
    literal=agree(exact_hues,True)
    result=dict(us_accessions=len(base),us_domestic=sum(r['domestic'] for r in base.values()),uk_accessions=len(uk),
        source_code_lists=len(book),uk_result_pages=sum(v['pages'] for v in read(D/'uk-list-coverage.json').values()),
        accession_codes_confirmed=len(stable),us_domestic_one_code=sum(r['domestic'] and len(crosscodes[i])==1 for i,r in base.items()),
        uk_cards=len(ukcards),uk_cards_with_local_flesh=sum(any(v['local'] for v in c['flesh']) for c in ukcards.values()),
        us_cards=len(cards),edges=len(edges),card_links=len(read(D/'card-identity-edges.json')),
        literal_concordant_after_us_screen=literal,strict_colour_pairs_upper=matching_count(literal),
        shade_diagnostic_before_screen=diagnostic,shade_bound_before=matching_count(diagnostic),
        shade_diagnostic_after_screen=screened,shade_bound_after=matching_count(screened),
        checked_responses=sum(bool(r.get('sha')) for r in source.values()),
        failed_requests=[k for k,v in source.items() if v.get('status')!=200],
        scope='Six frozen USDA single-colour lists; five NFC filter lists. Exact normalized primary-name edges for numerical sensitivity bounds; not the worldwide cultivar population.')
    assert (len(base),len(uk),len(edges))==(1052,1612,63) and diagnostic=={'white':22,'yellow':6,'green':1}
    assert result['strict_colour_pairs_upper']==0 and result['shade_bound_before']==7
    save(D/'validation.json',result)
    print(result,flush=True)


if __name__=='__main__':
    verify()
