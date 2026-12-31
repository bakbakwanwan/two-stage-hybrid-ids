"""Shared calculations for archived counts and fresh predictions."""
import csv

def metrics(tn,fp,fn,tp):
    n = tn+fp+fn+tp
    return dict(n=n,tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/n,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn),fpr=fp/(fp+tn))

def save(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def export(folder,y,gate,mask,answers):
    import numpy as np
    pred = dict(fast_gate=gate,always_attack=gate|mask,always_benign=gate&~mask)
    latency = []
    indices = np.flatnonzero(mask)
    for method in ('llm_only','cti_augmented'):
        selected = [answers[int(i),method] for i in indices]
        pred[method] = gate.copy()
        pred[method][mask] = [r['final'] for r in selected]
        latency.append(dict(method=method,requests=len(selected),
                            unknown=sum(r['status']=='UNKNOWN' for r in selected),
                            invalid=sum(r['status'] not in ('VALID','UNKNOWN') for r in selected),
                            provided=sum(r['provided'] for r in selected),
                            additional_ms_per_flow=sum(r['ms'] for r in selected)/len(y)))
    save(folder/'inference.csv',latency)
    save(folder/'metrics.csv',[dict(method=k,**metrics(*map(int,np.bincount(2*y+v,minlength=4))))
                               for k,v in pred.items()])
    error = gate!=y
    save(folder/'routing.csv',[dict(deferred=mask.sum(),rate=mask.mean(),
        caught_fp=(mask & error & gate).sum(),caught_fn=(mask & error & ~gate).sum(),
        error_capture=(mask & error).sum()/error.sum(),outside_errors=(error & ~mask).sum())])
    paired = []
    correct = pred['cti_augmented']==y
    for key in ['fast_gate','llm_only']:
        wrong = pred[key]!=y
        good,bad = (wrong & correct).sum(), (~wrong & ~correct).sum()
        paired.append(dict(baseline=key,improved=good,worsened=bad,net=good-bad))
    save(folder/'paired.csv',paired)
