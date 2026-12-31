"""Verify report aggregates using only the Python standard library."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean, median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hybrid_ids.common import ROOT, check
from hybrid_ids.evaluation.metrics import metrics

RESULTS = ROOT/'results'
CASES = {
    'stratified/confidence': (343040,1640,19,1.070,(536,900),((4,214),(404,142))),
    'chronological/random': (547557,2737,1272,.355,(911,662),((1175,115),(1082,65))),
    'chronological/confidence': (547557,176954,175072,26.453,(72955,16627),((158631,1143),(122821,1378)))}
METHODS = ['fast_gate','always_attack','always_benign','llm_only','cti_augmented']

def rows(folder,name):
    with (RESULTS/folder/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def verify_case(folder):
    n,k,caught,latency,unknown,pairs = CASES[folder]
    errors = {}
    data = rows(folder,'metrics')
    check(sorted(r['method'] for r in data)==sorted(METHODS),folder)
    for row in data:
        method = row['method']
        tn,fp,fn,tp = [int(row[key]) for key in ('tn','fp','fn','tp')]
        check(min(tn,fp,fn,tp)>=0 and tn+fp+fn+tp==n and tp+fn==(56459 if n==343040 else 254946),method)
        errors[method] = fp+fn
        calculated = metrics(tn,fp,fn,tp)
        for key,value in calculated.items():
            if value is None:
                check(row[key]=='',key)
            else:
                check(isclose(value,float(row[key]),abs_tol=1e-12,rel_tol=1e-12),f'{folder}/{method}/{key}')
        print(f"{folder:26} {method:16} Recall {calculated['recall']:.2%}   F1 {calculated['f1']:.2%}")
    route, = rows(folder,'routing')
    check(int(route['deferred'])==k and int(route['caught_fp'])+int(route['caught_fn'])==caught
          and isclose(float(route['rate']),k/n) and isclose(float(route['error_capture']),caught/errors['fast_gate'])
          and int(route['outside_errors'])==errors['fast_gate']-caught,folder)
    for pair,(good,bad),key in zip(rows(folder,'paired'),pairs,['fast_gate','llm_only'],strict=True):
        check(pair['baseline']==key and int(pair['improved'])==good and int(pair['worsened'])==bad
              and good-bad==int(pair['net'])==errors[key]-errors['cti_augmented'],folder)
    for row,u,key in zip(rows(folder,'inference'),unknown,METHODS[-2:],strict=True):
        check(row['method']==key and int(row['requests'])==k and int(row['unknown'])==u,folder)
        if key=='cti_augmented':
            check(round(float(row['additional_ms_per_flow']),3)==latency,folder)

def verify_models():
    data = rows('model_selection','ml')
    expected = {'LightGBM':(0,.000069,.5442),'XGBoost':(0,0,.2637),'RandomForest':(0,.000138,13.0951),
                'DecisionTree':(.1232,.023021,.0997),'LogisticRegression':(7.6223,.103388,.2217),
                'FT-Transformer':(.0022,.003033,1.2962)}
    check(len(data)==30,'ML count')
    for model,target in expected.items():
        runs = [r for r in data if r['model']==model]
        check(sorted(int(r['seed']) for r in runs)==list(range(42,47)),model)
        for r in runs:
            check(int(r['tp'])+int(r['fn'])==71907 and int(r['tn'])+int(r['fp'])==290168
                  and isclose(int(r['tp'])/71907,float(r['attack_recall']))
                  and isclose(int(r['fp'])/290168,float(r['fpr'])),model)
        summary = (round(100*mean(float(r['attack_recall']) for r in runs),4),
                   round(100*mean(float(r['fpr']) for r in runs),6),
                   round(median(float(r['pipeline_p95_ms']) for r in runs),4))
        check(summary==target,(model,summary))
    llms = rows('model_selection','llm')
    check(len(llms)==7 and sum(r['follow_up']=='True' for r in llms)==5 and
          [r['model'] for r in llms if r['integrated']=='True']==['Qwen3-4B'],'Table 7 inventory')

if __name__=='__main__':
    verify_models()
    for case in CASES:
        verify_case(case)
    print('Verified 30 ML runs, 15 test conditions and 6 paired comparisons.')
