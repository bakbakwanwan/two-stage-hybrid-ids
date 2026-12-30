"""Paired descriptive statistics. Only use complete, frozen runs."""
from collections import defaultdict
from statistics import mean, median, stdev

from .metrics import ratio

METRICS = ('accuracy', 'precision', 'attack_recall', 'f1', 'fpr', 'roc_auc', 'ap')


def distribution(values):
    return dict(n=len(values), mean=mean(values) if values else None,
                median=median(values) if values else None,
                sd=stdev(values) if len(values) > 1 else None)


def summarize(records, reference):
    # Pair by split ID and model seed, never by the position of a successful job.
    groups = defaultdict(dict)
    holdouts = defaultdict(dict)
    for job, report in records:
        split, seed, name = job['split_id'], job['model_seed'], job['model']
        for cohort in ('all', 'new_key', 'without_attempted', 'new_without_attempted'):
            if cohort not in report:
                continue
            view = report[cohort]
            groups[(split.split('-')[0], cohort, split, seed)][name] = view['fixed']
            if job['held_out']:
                holdouts[(name, cohort)][job['held_out']] = view['attacks']['unseen']

    stats = defaultdict(list)
    for (scenario, cohort, split, seed), group in groups.items():
        for metric in METRICS:
            ref = group[reference][metric]
            sign = -1 if metric == 'fpr' else 1
            for name, row in group.items():
                value = row[metric]
                delta = None if ref is None or value is None else value - ref
                # Average tied ranks only among complete six-way comparisons.
                rank = None
                if all(r[metric] is not None for r in group.values()):
                    better = sum(sign * (r[metric] - value) > 0 for r in group.values())
                    tied = sum(r[metric] == value for r in group.values())
                    rank = 1 + better + (tied - 1) / 2
                stats[(scenario, cohort, metric, name)].append(
                    dict(split=split, model_seed=seed, value=value, delta=delta, rank=rank))

    comparisons = []
    for (scenario, cohort, metric, name), rows in stats.items():
        values = [r['value'] for r in rows if r['value'] is not None]
        ranks = [r['rank'] for r in rows if r['rank'] is not None]
        deltas = [r['delta'] for r in rows if r['delta'] is not None]
        better = [d * (-1 if metric == 'fpr' else 1) for d in deltas]
        comparisons.append(dict(scenario=scenario, cohort=cohort, metric=metric, model=name,
                                score=distribution(values), paired_delta=distribution(deltas),
                                rank=distribution(ranks), wins=sum(d > 0 for d in better),
                                ties=better.count(0), losses=sum(d < 0 for d in better),
                                pairs=rows))
    s3 = []
    for (name, cohort), types in holdouts.items():
        rates = [v['recall'] for v in types.values() if v['recall'] is not None]
        hits = sum(v['hits'] for v in types.values())
        support = sum(v['support'] for v in types.values())
        s3.append(dict(model=name, cohort=cohort, by_type=types, defined_types=len(rates),
                       macro=mean(rates) if rates else None, weighted=ratio(hits, support),
                       hits=hits, support=support))
    return dict(reference=reference, comparisons=comparisons, s3_unseen=s3)
