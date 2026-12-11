import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from experiments.byte_transformer.prepare_bpe_slice import encode_slice

out = Path(__file__).resolve().parent
root = out.parents[2]
base = root/'runs/byte_transformer/enwik9-raw-bpe2048-full-corpus-20261210a/data'
meta = json.loads((base/'dataset.json').read_text())
tok = Tokenizer.from_file(str(base/'tokenizer.json'))
lengths = np.array(meta['token_byte_lengths'])
with (root/'data/enwik9').open('rb') as raw:
    for name, offset, size in [('fresh',0,50_000_000), ('continued',50_000_000,50_000_000), ('probe',100_000_000,1_000_000)]:
        raw.seek(offset)
        chunk=raw.read(size)
        p=out/name/'data'
        p.mkdir(parents=True,exist_ok=True)
        info=encode_slice(tok,chunk,p/'train.u16',lengths) | dict(offset=offset,filename='train.u16')
        (p/'dataset.json').write_text(json.dumps(meta | dict(splits={'train':info})))
        print(name,info, 'updates', -(-info['tokens']//32768),flush=True)
