"""Thursday validation, six estimators and five training seeds."""
from pathlib import Path
import sys
import csv
import argparse
import statistics
from tempfile import TemporaryDirectory
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hybrid_ids.common import ROOT
from hybrid_ids.data.prepare import load
from hybrid_ids.fast_gate.models import fit
from hybrid_ids.fast_gate.latency import benchmark

def main():
    specs = yaml.safe_load((ROOT/'configs/models.yaml').read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',choices=list(specs))
    args = parser.parse_args()
    x,y,_,role = load('chronological')
    valid = np.flatnonzero(role==2)
    val,truth = x[valid],y[valid]
    cfg = dict(cpu_threads=1,threshold=.5,warmup=100,latency_samples=10000,batches=[])
    out = ROOT/'runs'
    out.mkdir(exist_ok=True)
    with (out/('validation_'+(args.model or 'all')+'.csv')).open('x',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('model seed tp fp tn fn attack_recall fpr pipeline_p95_ms'.split())
        for name,spec in specs.items():
            if args.model and name!=args.model:
                continue
            for seed in range(42,47):
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)
                    model = fit(x[role==1],y[role==1],name,spec,seed,4,path,None,lambda **kw: print(kw))
                    model.save(path)
                    pred = model.predict(val)>=.5
                    tn,fp,fn,tp = np.bincount(2*truth+pred,minlength=4)
                    times = [benchmark(path,path,val,valid,cfg,True)['pipeline']['p95_ms'] for _ in range(5)]
                    writer.writerow([name,seed,tp,fp,tn,fn,tp/(tp+fn),fp/(fp+tn),statistics.median(times)])
                    stream.flush()

if __name__=='__main__':
    main()
