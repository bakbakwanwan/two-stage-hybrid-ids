import sys
from pathlib import Path
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hybrid_ids.data.prepare import fetch, prepare
from hybrid_ids.deep_guard.files import config, CACHE, download
from hybrid_ids.deep_guard.corpus import build

def prepare_cti():
    from hybrid_ids.deep_guard.passages import prepare as segment
    cfg = config()
    build(fetch=True)
    for t in cfg['tokenizers']:
        url = f"https://huggingface.co/{t['model']}/resolve/{t['revision']}/tokenizer.json"
        download(url,CACHE/t['revision']/'tokenizer.json')
    stats = segment()
    if stats['sha256']!=cfg['passages_sha256'] or stats['corpus_sha256']!=cfg['corpus_sha256']:
        raise ValueError('CTI document or passage mismatch')
    print(stats['passages'],'passages')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true',help='Fetch and extract the dataset archive')
    parser.add_argument('--cti-only',action='store_true',help='Build the CTI corpus and passages instead')
    args = parser.parse_args()
    if args.cti_only:
        prepare_cti()
    else:
        if args.download:
            fetch()
        prepare()
