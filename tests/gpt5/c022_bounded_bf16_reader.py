"""Read verified local safetensors ranges with a bounded host transfer buffer."""

from functools import lru_cache
import json
from math import prod
from pathlib import Path
import struct


BUFFER_BYTES = 32 * 2**20


@lru_cache(maxsize=32)
def tensor_index(path):
    with path.open('rb') as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError('incomplete safetensors header length')
        length, = struct.unpack('<Q', prefix)
        if not 1 <= length <= 16 * 2**20:
            raise ValueError('safetensors header exceeds read budget')
        header = stream.read(length)
        if len(header) != length:
            raise ValueError('incomplete safetensors header')
        return 8 + length, json.loads(header), path.stat().st_size


def bf16_range(path, tensor):
    base, index, file_size = tensor_index(path)
    entry = index[tensor]
    shape = tuple(entry['shape'])
    start, end = entry['data_offsets']
    if (entry['dtype'] != 'BF16' or any(type(n) is not int or n < 1 for n in shape)
            or not 0 <= start <= end <= file_size - base or end-start != prod(shape)*2):
        raise ValueError(f'invalid verified BF16 tensor range: {tensor}')
    return shape, base + start


def range_chunks(path, offset, count, buffer_bytes=BUFFER_BYTES):
    """Yield views valid until the next iteration; file mapping is unnecessary."""
    if not (0 <= offset and 0 <= count and offset + count <= path.stat().st_size
            and 2 <= buffer_bytes <= BUFFER_BYTES and offset % 2 == count % 2 == buffer_bytes % 2 == 0):
        raise ValueError('invalid BF16 range or transfer buffer')
    buffer = memoryview(bytearray(min(count, buffer_bytes)))
    with path.open('rb', buffering=0) as stream:
        stream.seek(offset)
        remaining = count
        while remaining:
            wanted = buffer[:min(remaining, len(buffer))]
            filled = 0
            while filled < len(wanted):
                n = stream.readinto(wanted[filled:])
                if not n:
                    raise OSError('verified safetensors ended during tensor range read')
                filled += n
            yield wanted
            remaining -= filled


def load_bf16(path, tensor, device):
    """Copy one tensor bitwise to its destination with at most 32 MiB host staging."""
    import torch

    path = Path(path).resolve(strict=True)
    shape, offset = bf16_range(path, tensor)
    flat = torch.empty(prod(shape), dtype=torch.bfloat16, device=device)
    start = 0
    for chunk in range_chunks(path, offset, flat.numel()*2):
        temp = torch.frombuffer(chunk, dtype=torch.bfloat16)
        stop = start + temp.numel()
        flat[start:stop].copy_(temp, non_blocking=False)
        start = stop
    assert start == flat.numel()
    return flat.reshape(shape)


def bounded_engine(engine_class):
    """Keep the original CUDA computation and swap only host weight staging."""
    class BoundedEngine(engine_class):
        def weight(self, name):
            return load_bf16(self.folder / self.index[name], name, 'cuda')

        def load(self, index):
            block = self.layers[index]
            state = {name: self.weight(f'model.layers.{index}.{name}') for name in block.state_dict()}
            block.load_state_dict(state, assign=True, strict=True)

    return BoundedEngine
