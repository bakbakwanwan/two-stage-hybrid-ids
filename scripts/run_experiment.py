from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hybrid_ids.common import ROOT
from hybrid_ids.pipeline import run

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Use a local llama.cpp server for the integrated evaluation')
    parser.add_argument('--split',choices=['stratified','chronological'],required=True)
    parser.add_argument('--port',type=int,default=8080)
    args = parser.parse_args()
    run(args.split,args.port,ROOT/'runs'/args.split)
