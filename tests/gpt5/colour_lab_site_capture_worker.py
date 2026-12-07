"""Collect the approved, token-aligned colour and shape field on one GPU."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

from colour_coordinates_reuse import ROOT, lines, read, save
from c022_bounded_bf16_reader import bounded_engine
from shared.dist_protocol.mechanism_trace import GpuLease

sys.path.insert(0, str(ROOT / 'tests/glm5'))
from kv_bf_q14 import Engine
from long_color_binding import progress
from real_object_color_atlas import logits_info


BATCH, WIDTH, CAP = 8, 80, 8
SITES = ('pre_name', 'noun', 'period', 'cue', 'answer')


def run(directory):
    import torch

    items = lines(directory / 'questions.jsonl')
    groups = read(directory / 'frozen-coordinates.json')['word_token_ids']
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Native CUDA BF16 is required')
    if len(items) not in (16, 192) or any(len(r['input_ids'])+CAP>WIDTH for r in items):
        raise ValueError('Approved dimensions differ')
    started = time.monotonic()
    partial = [[] for _ in items]
    first, ended = {}, set()
    print(f'Prefill 0/{len(items)}; BF16 CUDA with 32 MiB bounded reads.', flush=True)
    save(directory / 'worker-start.json', {'since_monotonic': started})
    with GpuLease(), torch.inference_mode():
        model = bounded_engine(Engine)()
        try:
            eos = model.model.generation_config.eos_token_id
            eos = {eos} if isinstance(eos, int) else set(eos)
            triangle = torch.ones((WIDTH, WIDTH), dtype=torch.bool, device='cuda').tril()
            batch_positions = torch.arange(BATCH, device='cuda')[:, None]

            def bits(tensor):
                return tensor.contiguous().view(torch.uint16).cpu().numpy()

            for step in range(CAP):
                active = [i for i, row in enumerate(items) if step == 0 or (row['continue_generation'] and i not in ended)]
                if not active:
                    break
                step_start = time.monotonic()
                chunks = []
                for start in range(0, len(active), BATCH):
                    real = active[start:start+BATCH]
                    padded = real+[real[-1]]*(BATCH-len(real))
                    seqs = [items[i]['input_ids']+partial[i] for i in padded]
                    left = [WIDTH-len(seq) for seq in seqs]
                    ids = torch.tensor([[model.tok.pad_token_id]*pad + seq for pad,seq in zip(left,seqs,strict=True)],device='cuda')
                    valid = torch.arange(WIDTH,device='cuda')[None,:]>=torch.tensor(left,device='cuda')[:,None]
                    pos = (valid.cumsum(-1)-1).masked_fill(~valid,0)
                    x = model.decoder.embed_tokens(ids)
                    fields = {}
                    if step == 0:
                        sites = torch.tensor([[pad+items[i]['sites'][s] for s in SITES] for i,pad in zip(padded,left,strict=True)],device='cuda')
                        spans = [[pad+s for s in items[i]['span']] for i,pad in zip(padded,left,strict=True)]
                        fields = {'embed':bits(x[batch_positions[:,0],sites[:,1]]),
                                  'span_mean':torch.stack([x[j,s].float().mean(0) for j,s in enumerate(spans)]).cpu().numpy()}
                    else:
                        sites = None
                    chunks.append({'real':real,'x':x.cpu(),'pos':pos,'mask':valid[:,None,None,:]&triangle,'sites':sites,'fields':fields})

                for block in range(40):
                    with model.block(block) as layer:
                        for chunk in chunks:
                            x = chunk['x'].cuda()
                            q,k,v = model.qkv(layer,x,model.rope(x,chunk['pos']))
                            head = model.attention(layer,q,k,v,chunk['mask']).reshape_as(x)
                            post = x+layer.self_attn.o_proj(head)
                            y = post+layer.mlp(layer.post_attention_layernorm(post))
                            if step==0 and block in (20,39):
                                chunk['fields'][f'after{block}'] = bits(y[batch_positions,chunk['sites']])
                            chunk['x'] = y.cpu() if block<39 else y[:,-1].contiguous().cpu()
                    if block in (0,7,15,23,31,39):
                        progress(f'greedy step {step+1}/{CAP}, {len(active)} active',block+1,40,step_start,model)

                for chunk in chunks:
                    logits = model.logits(chunk['x'].cuda())
                    top = logits.argmax(-1).tolist()
                    if step==0:
                        archived_bits = bits(chunk['x'])
                        if not np.array_equal(archived_bits,chunk['fields']['after39'][:,-1]):
                            raise ValueError('Captured B39 final state differs from the state used for logits')
                        scores = logits_info(logits,groups).cpu().tolist()
                        for j,i in enumerate(chunk['real']):
                            first[i] = {'first_id':top[j],'scores':scores[j]}
                    for j,i in enumerate(chunk['real']):
                        if items[i]['continue_generation']:
                            partial[i].append(top[j])
                            if top[j] in eos:
                                ended.add(i)
                if step==0:
                    values = {k:np.concatenate([c['fields'][k][:len(c['real'])] for c in chunks]) for k in chunks[0]['fields']}
                    np.savez_compressed(directory/'native-field.npz',ids=[r['case_id'] for r in items],positions=[
                        [r['sites'][k] for k in SITES] for r in items],token_ids=[
                        [r['input_ids'][r['sites'][k]] for k in SITES] for r in items],**values)
                save(directory/'greedy-progress.json',{'step':step+1,'eos':sorted(ended),'generated_ids':partial,'first':first})
                print(f'Completed step {step+1}; EOS {len(ended)}; elapsed {time.monotonic()-started:.1f}s.',flush=True)

            result = []
            for i,row in enumerate(items):
                generated = partial[i]
                text = model.tok.decode(generated[:-1] if i in ended else generated,skip_special_tokens=False) if row['continue_generation'] else None
                word = text.strip().casefold() if i in ended else None
                word = 'gray' if word=='grey' else word
                result.append({'case_id':row['case_id'],'generated_ids':generated,'eos':i in ended,'output':text,'word':word,
                               'correct':word==row['expected'],'first_text':model.tok.decode([first[i]['first_id']]),**first[i]})
            save(directory/'native-answers.json',result)
        finally:
            model.close()
    print(f'GPU lease released after {time.monotonic()-started:.1f}s.',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    run(parser.parse_args().output)
