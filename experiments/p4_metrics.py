"""Frozen P4 arm metrics. Inputs are aligned binary vectors, C0/C1 after fallback."""
from numbers import Integral

def ratio(a,b):
    return a/b if b else None

def binary(values):
    seq=list(values)
    if not all(v in (0,1) for v in seq):
        raise ValueError('nonbinary value')
    return list(map(int,seq))

def stats(y,p):
    counts=[0]*4
    for a,b in zip(y,p,strict=True):
        counts[2*a+b]+=1
    tn,fp,fn,tp=counts
    pos=ratio(2*tp,2*tp+fp+fn)
    neg=ratio(2*tn,2*tn+fp+fn)
    return dict(n=len(y),tn=tn,fp=fp,fn=fn,tp=tp,accuracy=ratio(tp+tn,len(y)),
        precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=pos,fpr=ratio(fp,fp+tn),
        fnr=ratio(fn,tp+fn),macro_f1=None if None in (pos,neg) else (pos+neg)/2)

def evaluate(ids,y,gate,mask,answered_ids,c0,c1):
    ids=list(ids)
    y,b,m,a,c=map(binary,(y,gate,mask,c0,c1))
    if len(set(ids))!=len(ids) or not len(ids)==len(y)==len(b)==len(m) or not ids:
        raise ValueError('full population mismatch')
    idx=[i for i,v in enumerate(m) if v]
    if [ids[i] for i in idx]!=list(answered_ids) or len(a)!=len(c) or len(a)!=len(idx):
        raise ValueError('paired order or length mismatch')
    n=len(idx)
    truth=[y[i] for i in idx]
    old=[b[i] for i in idx]
    base=stats(y,b)
    errors=base['fp']+base['fn']
    caught=sum(t!=v for t,v in zip(truth,old))
    report=dict(deferred=n,rate=n/len(y),coverage=1-n/len(y),
                caught_fn=stats(truth,old)['fn'],caught_fp=stats(truth,old)['fp'],
                error_capture=ratio(caught,errors),outside_errors=errors-caught,arms={})
    for arm,sub in [('B0',old),('B1',[1]*n),('B2',[0]*n),('C0',a),('C1',c)]:
        pred=b.copy()
        for i,v in zip(idx,sub):
            pred[i]=v
        full=stats(y,pred)
        fixed=sum(t!=v and t==w for t,v,w in zip(truth,old,sub))
        damaged=sum(t==v and t!=w for t,v,w in zip(truth,old,sub))
        net=fixed-damaged
        if net!=errors-full['fn']-full['fp']:
            raise ValueError('net mismatch')
        report['arms'][arm]=dict(full=full,subset=stats(truth,sub),corrected=fixed,
            damaged=damaged,net=net,net_gain=ratio(net,n),accuracy_delta=net/len(y))
    good=sum(t!=v and t==w for t,v,w in zip(truth,a,c))
    bad=sum(t==v and t!=w for t,v,w in zip(truth,a,c))
    if good-bad!=report['arms']['C1']['net']-report['arms']['C0']['net']:
        raise ValueError('paired mismatch')
    report['paired']=dict(improved=good,worsened=bad,net=good-bad)
    return report

if __name__=='__main__':
    import itertools
    r=range(3)
    cases=0
    for y,b,m in itertools.product(itertools.product([0,1],repeat=3),repeat=3):
        ids=[i for i in r if m[i]]
        for a,c in itertools.product(itertools.product([0,1],repeat=len(ids)),repeat=2):
            out=evaluate(r,y,b,m,ids,a,c)
            assert out['arms']['B0']['net']==0
            assert out['arms']['C1']['net']==sum(int(c[j]==y[i])-int(b[i]==y[i]) for j,i in enumerate(ids))
            cases+=1
    try:
        evaluate(r,[0]*3,[0]*3,[1,1,0],[1,0],[1,0],[0,1])
    except ValueError:
        pass
    else:
        raise AssertionError('unexpected row order')
    print('PASS', cases,'and order check')
