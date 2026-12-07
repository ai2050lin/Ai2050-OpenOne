"""Export and install lossless Qwen3-14B Goodfire data for the 3D workspace."""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from . import native_mlp_pack as middle
    from . import qwen14_mlp_pack as transport
else:
    import native_mlp_pack as middle
    import qwen14_mlp_pack as transport


NAMESPACE = 'workspace_mlp_atlases'
SCHEMA = 'workspace_mlp_display_manifest.v1'
MIDDLE_RUN = 'QWEN14-GOODFIRE-B18-B28-20261113-v2'
SOURCE_BLOCKS = {MIDDLE_RUN: range(18, 29), transport.RUN_V2: range(28, 40)}
SHARED_FILES = ('documents.json', 'tokenizer.json', 'QWEN-LICENSE.txt', 'WEIGHT-NOTICE.txt')


def members(blocks):
    return {*SHARED_FILES, *(f'B{block}-{suffix}' for block in blocks
        for suffix in ('A.npy', 'profile.json', 'cues.json'))}


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate(manifest):
    allowed = SOURCE_BLOCKS.get(manifest['run_id'])
    blocks = manifest['blocks']
    if (manifest['schema'], manifest['model_snapshot'], manifest['width'], manifest['kind']) != (
        SCHEMA, transport.SNAPSHOT, 17408, 'real'
    ) or not allowed or not blocks or any(type(block) is not int or block not in allowed for block in blocks):
        raise ValueError('Wrong display archive identity, layer range or width')
    if blocks != sorted(set(blocks)) or not is_sha256(manifest['source_revision']):
        raise ValueError('Invalid block list or source revision')
    required = members(blocks)
    files = {}
    for item in manifest['files']:
        name = item['path']
        if name not in required or name in files or 'source_run' in item:
            raise ValueError('Unexpected, repeated or non-standalone display archive entry')
        if type(item['bytes']) is not int or not 0 < item['bytes'] <= 4*2**30 or not is_sha256(item['sha256']):
            raise ValueError('Invalid display archive member size or checksum')
        files[name] = item
    if files.keys() != required:
        raise ValueError('Missing files required for 3D statistics and sample activation')
    return files


def build(source, out, blocks):
    source = Path(source).resolve()
    raw = (source / 'manifest.json').read_bytes()
    original = json.loads(raw)
    run = original['run_id']
    original_files = (middle.validate if run == MIDDLE_RUN else transport.validate)(original)
    blocks = sorted(set(blocks))
    if run not in SOURCE_BLOCKS or not blocks or set(blocks) - set(original['blocks']):
        raise ValueError('Requested blocks are outside this supported archive')
    # The full late archive uses links to its base for some files. The display package carries
    # its own copies with the same bytes and hash, so it can be installed independently.
    files = [{key: original_files[name][key] for key in ('path', 'bytes', 'sha256')}
             for name in sorted(members(blocks))]
    manifest = dict(schema=SCHEMA, kind='real', run_id=run, blocks=blocks, width=original['width'],
                    model_snapshot=original['model_snapshot'], source_revision=hashlib.sha256(raw).hexdigest(),
                    files=files)
    return transport.build(source, out, validator=validate, manifest_bytes=json.dumps(manifest).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    build_cmd = commands.add_parser('build')
    build_cmd.add_argument('--source', required=True)
    build_cmd.add_argument('--out', required=True)
    build_cmd.add_argument('--blocks', nargs='+', type=int, required=True)
    install_cmd = commands.add_parser('import')
    install_cmd.add_argument('--archive', required=True)
    install_cmd.add_argument('--data-dir', required=True)
    args = parser.parse_args()
    try:
        result = (build(args.source, args.out, args.blocks) if args.action == 'build' else
                  transport.install(args.archive, args.data_dir, validator=validate, namespace=NAMESPACE))
    except transport.StorageBlocked as error:
        transport.stop_with_notice(error)
    else:
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
