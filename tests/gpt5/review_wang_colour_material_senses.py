"""Join anonymous public hue counts with the frozen exposure and tokenizer audit."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from transformers import AutoTokenizer

from audit_same_colour_holdout_readiness import exposure_graph, name_key, tokenize
from audit_targeted_human_colour_material import EXTERNAL, MODEL, OUT, READINESS, WORDNET, file_sha, read, save


SCOPE_CHECKS = {
    'hawthorn': {'reason':'English WordNet item is the tree or shrub, but the source grouped the referent with edible fruit.',
                 'reference':'https://plants.ces.ncsu.edu/plants/crataegus-pinnatifida/common-name/chinese-hawthorn/'},
    'loofah': {'reason':'English first sense is a mature, dried sponge. The independently described immature fruit is green and the mature dried form is tan.',
               'reference':'https://plants.ces.ncsu.edu/plants/luffa-aegyptiaca/common-name/luffa-sponge/', 'botanical_family':'Cucurbitaceae'},
    'waxgourd': {'reason':'No exact frozen WordNet category for the name. Green rind, white flesh and the white wax on mature fruit have distinct scopes.',
                 'reference':'https://www.nparks.gov.sg/florafaunaweb/flora/5/8/5878',
                 'maturity_reference':'https://plantuse.plantnet.org/en/Benincasa_hispida_%28PROTA%29', 'botanical_family':'Cucurbitaceae'},
    'chili': {'reason':'The common English dish sense is a competing interpretation of the translated fruit name.',
              'family_exposure':'Old material contains related chile pepper names. The original historical WordNet/lexeme family rule flags the candidate.'},
}

SOURCES = [
    {'id':'brus_edinburgh', 'bins':['noun.artifact 1/1','noun.animal 1/1','noun.food 1/1'],
     'url':'https://era.ed.ac.uk/server/api/core/bitstreams/81c8f416-c040-415f-a17d-7da25f8b9aed/content',
     'checked':'pp. 13–14 and appendix. 515 line drawings, 20 participants, 121 items reached 80% in a closed palette with no-typical option. Ghost/white is an example.',
     'reason':'The class threshold and example are published, but no 121-item tally list was verified. Visual shape and provided alternatives differ from the free-recall target. Ghost was already a Phase 3632 candidate.', 'admitted':False},
    {'id':'hocking', 'bins':['noun.artifact 1/1','noun.artifact 2/2','noun.food 1/1','noun.food 2/2'],
     'url':'https://www.rotman-baycrest.on.ca/files/publicationmodule/%40random4824abb32cfea/Hocking_2008_Brain_Research.pdf',
     'checked':'Original stimulus appendix lists 24 artifact and 24 natural prototypically coloured objects.',
     'reason':'Item names support prospecting. The appendix does not publish first-hue and runner-up vote counts for those names.', 'admitted':False},
    {'id':'retter', 'bins':['noun.animal 1/1','noun.artifact 1/1','noun.food 2/2'],
     'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC10527505/',
     'checked':'110 people, grayscale images and a fixed palette, 24 selected stimuli, only category-average agreement 93–96%. Thesis explicitly assigns eggplant to blue experimental bin despite a purple response.',
     'reason':'The class-average agreement and colour condition do not establish each individual item’s open typical colour.', 'admitted':False},
    {'id':'retter_thesis_detail', 'bins':['noun.food 2/2'],
     'url':'https://orbilu.uni.lu/bitstream/10993/61450/1/Retter_PhDThesis_UNR.pdf',
     'checked':'Author thesis, Chapter 4 p. 93, confirms the eggplant stimulus category and response mismatch.',
     'reason':'Same Retter experiment and no independent additional votes. Kept as cross-reference only.', 'admitted':False},
    {'id':'valenta', 'bins':['noun.plant 3/3','noun.plant 4/4','noun.food 2/2'],
     'url':'https://doi.org/10.1002/ece3.8093', 'data_url':'https://doi.org/10.5061/dryad.nk98sf7tq',
     'checked':'786 observers selected a colour for target fruit circled in each of 67 species photographs. The paper also reports measured reflectance.',
     'reason':'The scores describe a circled visual exemplar. They are not name-only agreement and cannot alone show a single type-level dominant colour across maturity/parts.', 'admitted':False},
    {'id':'kim_2019', 'bins':['noun.animal 1/1','noun.animal 2/2'],
     'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC6561279/',
     'checked':'A separate study from the earlier 2021 Kim source. Sorts 30 animals into appearance piles and collects sighted group descriptions.',
     'reason':'Pile labels and grouping convergence are not item-level free first-colour choices.', 'admitted':False},
    {'id':'mcrae_derived_y', 'bins':['noun.artifact 1/1','noun.animal 2/2','noun.food 2/2'],
     'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC4117240/',
     'checked':'Lists colour-noun pairs from semantic feature norms, accepted when at least 7/30 participants spontaneously produced the colour attribute.',
     'reason':'No direct first-choice hue count or closed full denominator of hue responses. Prior norm is the underlying source, not a second human sample.', 'admitted':False},
    {'id':'hsu', 'bins':['noun.artifact 1/1','noun.substance 1/1'],
     'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC3261614/',
     'checked':'Noun pairs with lighter/darker judgments and supplementary stimulus pairs.',
     'reason':'Luminance order provides no modal and runner-up hue counts.', 'admitted':False},
    {'id':'multi_image_english_names', 'bins':['noun.artifact 1/1','noun.artifact 2/2','noun.animal 2/2'],
     'url':'https://link.springer.com/article/10.3758/s13428-024-02380-w',
     'checked':'Four images per 200 objects, useful for sense and alternative names.',
     'reason':'Participant answers name the pictured object rather than reporting its remembered colour.', 'admitted':False},
]


def words():
    raw = {}
    with ZipFile(WORDNET / 'wordnet.zip') as z:
        for line in z.read('wordnet/data.noun').decode('ascii').splitlines():
            if line and not line.startswith(' '):
                raw[line.split()[0]] = line.split('|', 1)[1].strip()
    return raw


def review():
    aggregate = read(OUT / 'wang-aggregate.json')
    verified_plan = read(OUT / 'protocol.json')
    if file_sha(MODEL / 'tokenizer.json') != verified_plan['acquisition']['tokenizer_sha256']:
        raise ValueError('Different frozen tokenizer')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    nouns, inflections, attrs, old, old_senses, old_parents, old_tails = exposure_graph()
    glosses = words()
    previous = {row['name']:row for row in read(READINESS / 'case_results.json')}
    new = []
    for row in aggregate['records']:
        original = row['name_in_authors_table']
        noun = name_key('wax gourd' if original == 'waxgourd' else original)
        key = noun.replace(' ', '_')
        head = noun.split()[-1]
        sense = nouns.get(key) or next((nouns[w] for w in inflections.get(key, ()) if w in nouns), None)
        category, parents = attrs.get(sense, (None, []))
        issues = []
        if not row['passes_all_duplicate_handling_scenarios']:
            issues.append('source_first_hue_gate_failed')
        if noun in old or any(name_key(w) in old for w in inflections.get(key, ())):
            issues.append('historic_literal_or_inflection')
        if sense in old_senses:
            issues.append('historic_sense')
        if set(parents) & old_parents or {head, *inflections.get(head, ())} & old_tails:
            issues.append('historic_family')
        if category is None:
            issues.append('frozen_wordnet_category_unresolved')
        if original in SCOPE_CHECKS:
            issues.append('sense_or_part_state_unresolved')
        positions = tokenize(tokenizer, noun)
        if not positions:
            issues.append('tokens_not_aligned')
        if not issues:
            raise ValueError(f'{noun} needs a final cross-language sense and family audit before admission')
        row.update(name=noun, wordnet_sense=sense, wordnet_category=category, wordnet_gloss=glosses.get(sense),
                   positions=positions, scope_check=SCOPE_CHECKS.get(original), exclusion_reasons=issues,
                   original_reference_colours=previous.get(noun, {}).get('colours'))
        new.append(row)

    count = Counter(reason for row in new for reason in row['exclusion_reasons'])
    n_best = sum(row['passes_all_duplicate_handling_scenarios'] for row in new)
    novel_scored = [r['name'] for r in new if r['passes_all_duplicate_handling_scenarios'] and
                    not any(reason.startswith('historic_') for reason in r['exclusion_reasons'])]
    old_semantic_issues = []
    for noun in ('basketball', 'excavator', 'penny', 'shoes', 'duckling', 'seaweed'):
        row = previous[noun]
        old_semantic_issues.append({'name':noun,'frozen_lexname':row['category'],'gloss':glosses[row['sense']],
                                   'review':'withhold as pairing anchor pending exact material-sense or category check'})
    publication = 'https://psy.pku.edu.cn/docs/20250424160432127139.pdf'
    rows = [*SOURCES, {'id':'wang_public_first_colour', 'url':publication,
              'data_landing_page':'https://osf.io/2ehu3/?view_only=5708ee4f21994105a47582652d6e3282',
              'data_file_name':'Edata&BehavRating.zip', 'source_workbook':{k:v for k,v in aggregate.items() if k!='records'},
              'extractor_sha256':file_sha(Path(__file__).with_name('extract_wang_typical_colour_votes.py')),
              'material_join_sha256':file_sha(Path(__file__)), 'sources_ascertained':n_best, 'counts_multi':dict(count),
              'numeric_material_without_known_exposure_before_part_state_check':novel_scored,
              'records':new, 'anchor_sense_counterexamples':old_semantic_issues,
              'attachment_file_fetched':read(OUT / 'wang-access.json')[0],
              'admitted':False}]
    save(OUT / 'source-review.json', rows)
    print({'raw_name_records':len(new), 'passed_vote_count_in_all_scenarios':n_best,
           'novel_before_part_state_check':novel_scored, 'exclusions_multi':dict(count), 'validated_new_family':0}, flush=True)


if __name__ == '__main__':
    review()
