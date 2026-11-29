"""Read back C022 material sources and private center exposure before GPU use."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener
from zoneinfo import ZoneInfo

from verify_c022_center_online import CENTER, OUT, ROOT, TOKEN_FILE, Center, check_center
from scripts.prepare_fleet_release_review import NoRedirect
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read, read_trust
from shared.dist_protocol.test_archive import digest, file_sha


FROZEN = OUT.parent / 'private-lockbox-v3-final'
EXECUTION = FROZEN / 'execution'
MATERIALS = OUT.parent.parent / 'lockbox-revision-v3'
APPROVAL_SHA = '18e6d64e045b4f7787d3f5fba54fb9df0007111757b9e61a5c38ced2b5316735'
NODE_CREDENTIALS = Path('D:/ai2050_native/_agent_home/node_service/node_credentials.json')


def approved_plan():
    path = FROZEN / 'approval-plan.json'
    if file_sha(path) != APPROVAL_SHA:
        raise ValueError('approved C022 v3 executable plan was changed')
    plan = read(path)
    hashes = {MATERIALS / name: value for name, value in plan['material_hashes'].items()}
    hashes.update({ROOT / name: value for name, value in plan['code_sha256'].items()})
    hashes[MATERIALS / 'delivery-manifest.json'] = plan['materials_manifest_sha256']
    hashes[FROZEN / 'discovery-panels.private.json'] = plan['discovery_material_sha256']
    hashes[FROZEN / 'discovery-colour-references.private.json'] = plan['discovery_colour_references_sha256']
    if not all(file_sha(path) == value for path, value in hashes.items()):
        raise ValueError('approved input, reference or code hash changed')
    return plan


def source_checks():
    from io import BytesIO
    from pypdf import PdfReader
    from audit_fleet_lockbox_material import normalized
    from fleet_lockbox_atlas_extract import lines

    target = checked_dir(EXECUTION / 'colour-discovery-source-pdfs', 160 * 2**20,
                         operation='C022 发现题参照来源复核')
    refs = read(FROZEN / 'discovery-colour-references.private.json')

    def verify(ref):
        matches = []
        for source in ref['expected_source_candidates']:
            url = urlsplit(source['source_url'])
            name = source['file']
            if (url.scheme != 'https' or url.netloc != 'www.blascozumeta.com'
                    or Path(name).name != name or not name.endswith('.pdf')):
                raise ValueError('invalid frozen atlas source')
            path = target / name
            if path.exists():
                body = path.read_bytes()
            else:
                request = Request(url.geturl(), headers={'User-Agent': 'AI2050-source-review/1.0'})
                with build_opener(NoRedirect()).open(request, timeout=40) as stream:
                    body = stream.read(15 * 2**20 + 1)
            if len(body) > 15 * 2**20 or not body.startswith(b'%PDF') or sha256(body).hexdigest() != source['sha256']:
                raise ValueError('source PDF identity differs: ' + name)
            if not path.exists():
                path.write_bytes(body)
            pdf = PdfReader(BytesIO(body))
            pages = [normalized(lines(page.extract_text() or '')) for page in pdf.pages[:4]]
            if not pages or normalized(ref['taxon']) not in pages[0]:
                continue
            locators = [next((i for i, text in enumerate(pages, 1)
                              if ' ' + normalized(anchor) + ' ' in ' ' + text + ' '), None)
                        for anchor in ref['anchors']]
            if all(locators):
                matches.append({'item_id': ref['item_id'], 'source_url': source['source_url'],
                                'source_pdf_sha256': source['sha256'], 'pages': locators,
                                'locator_sha256': digest(list(zip(ref['anchors'], locators, strict=True)))})
        if len(matches) != 1:
            raise ValueError('missing or ambiguous independent colour reference for ' + ref['item_id'])
        return matches[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(verify, refs))
    assert len({row['item_id'] for row in results}) == 10
    save(EXECUTION / 'colour-discovery-source-readback.private.json', {'verified': True, 'rows': results})
    print('Verified 10 independent discovery PDFs, species headers and frozen locators.', flush=True)


def center_checks():
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, '1.0.53')
    creds = read(NODE_CREDENTIALS)
    if creds['node_id'] != 'NODE-9391' or creds['server'].rstrip('/') != CENTER:
        raise ValueError('trusted runner identity differs')
    read_trust(creds)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    if archive.request('/capabilities').get('private') is not True:
        raise ValueError('private archive missing')
    prior = read(MATERIALS / 'center-exposure-index.json')

    def refresh(row):
        endpoint, query = row['endpoint'], row['q']
        if endpoint not in {'runs', 'history'}:
            raise ValueError('invalid approved lookup endpoint')
        response = archive.request('/' + endpoint + '?' + urlencode({'q': query, 'limit': 100}))
        records = response.get('items', response.get('records', response.get('runs', [])))
        if len(records) != response['total']:
            raise ValueError('updated exposure search was truncated')
        return {'endpoint': endpoint, 'q': query, 'records': records}

    with ThreadPoolExecutor(max_workers=4) as pool:
        updated = list(pool.map(refresh, prior['queries']))
    save(EXECUTION / 'center-exposure-refresh.private.json', {'queries': updated, 'trusted_node': 'NODE-9391',
         'version': '1.0.53', 'external_participation': False,
         'checked_at': datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds')})
    print('Trusted node, private archive and 16 historical searches refreshed.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('center', 'sources'))
    stage = parser.parse_args().stage
    approved_plan()
    checked_dir(EXECUTION, 320 * 2**20, operation='C022 私有锁箱预检')
    if stage == 'sources':
        source_checks()
    else:
        center_checks()


if __name__ == '__main__':
    main()
