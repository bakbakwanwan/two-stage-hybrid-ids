"""P1 operating points. Only validation may supply fitted thresholds."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def ratio(num, den):
    return float(num / den) if den else None


def classification(y, pred):
    tn, fp, fn, tp = np.bincount(2 * y + pred, minlength=4).tolist()
    return dict(n=len(y), tn=tn, fp=fp, fn=fn, tp=tp, accuracy=ratio(tn+tp, len(y)),
                benign_n=tn+fp, fpr_resolution=ratio(1, tn+fp),
                precision=ratio(tp, tp+fp), attack_recall=ratio(tp, tp+fn),
                fpr=ratio(fp, fp+tn), f1=ratio(2*tp, 2*tp+fp+fn))


def operating_points(y, scores, config):
    """A null decision threshold means predict all benign. Null margin defers none."""
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('Both validation classes are required')
    fpr, recall, thresholds = roc_curve(y, scores, drop_intermediate=False)
    target = {}
    for alpha in config['target_fpr']:
        # ROC order is descending threshold, then nondecreasing FPR.
        indices = np.flatnonzero(fpr <= alpha)
        best = indices[np.argmax(recall[indices])]
        target[str(alpha)] = float(thresholds[best]) if best else None
    margins, counts = np.unique(abs(scores - config['threshold']), return_counts=True)
    totals = counts.cumsum()
    borders = {}
    for q in config['defer_budgets']:
        k = int(q * len(y))
        end = int(np.searchsorted(totals, k, side='right'))
        borders[str(q)] = dict(margin=float(margins[end-1]) if end else None,
                               accepted_count=int(totals[end-1]) if end else 0,
                               boundary_ties=int(counts[np.searchsorted(totals, k)]) if k else 0)
    return dict(threshold=config['threshold'], target_fpr=target, defer=borders, validation_n=len(y),
                primary=str(config['primary_defer_budget']))


def by_source(y, pred, source, sources, seen):
    attacks = y == 1
    seen_mask = np.isin(source, seen)
    groups = {'seen': seen_mask, 'unseen': ~seen_mask}
    groups.update({sources[i]: source == i for i in np.unique(source[attacks])})
    result = {}
    for name, mask in groups.items():
        support = int((mask & attacks).sum())
        hits = int(pred[mask & attacks].sum())
        result[name] = dict(support=support, hits=hits, recall=ratio(hits, support))
    a, b = result['seen']['recall'], result['unseen']['recall']
    result['recall_gap'] = None if a is None or b is None else a - b
    return result


def selective(y, pred, deferred):
    error = pred != y
    n = int(deferred.sum())
    total = int(error.sum())
    caught = int(error[deferred].sum())
    fn = error & (y == 1)
    fp = error & (y == 0)
    return dict(deferred=n, defer_rate=ratio(n, len(y)), coverage=ratio(len(y)-n, len(y)),
                caught_fn=int(fn[deferred].sum()), fn=int(fn.sum()),
                caught_fp=int(fp[deferred].sum()), fp=int(fp.sum()),
                caught=caught, errors=total, error_capture=ratio(caught, total),
                fn_capture=ratio(fn[deferred].sum(), fn.sum()),
                fp_capture=ratio(fp[deferred].sum(), fp.sum()),
                deferred_risk=ratio(caught, n), selective_risk=ratio(total-caught, len(y)-n),
                enrichment=ratio(caught*len(y), n*total))


def evaluate(y, scores, ids, source, sources, seen, policy):
    pred = scores >= policy['threshold']
    fixed = classification(y, pred)
    both = np.unique(y).size == 2
    fixed.update(roc_auc=float(roc_auc_score(y, scores)) if both else None,
                 ap=float(average_precision_score(y, scores)) if both else None,
                 auc_status='ok' if both else 'single_class' if len(y) else 'empty')
    target = {}
    for alpha, threshold in policy['target_fpr'].items():
        decisions = scores >= threshold if threshold is not None else np.zeros(len(y), bool)
        target[alpha] = classification(y, decisions)
    margin = abs(scores - policy['threshold'])
    order = np.lexsort((ids, margin))
    budgets = {}
    for q, boundary in policy['defer'].items():
        k = int(float(q) * len(y))
        ranked = np.zeros(len(y), dtype=bool)
        ranked[order[:k]] = True
        frozen = margin <= boundary['margin'] if boundary['margin'] is not None else np.zeros(len(y), bool)
        budgets[q] = dict(offline=selective(y, pred, ranked), fixed=selective(y, pred, frozen))
    return dict(fixed=fixed, target_fpr=target, selective=budgets,
                attacks=by_source(y, pred, source, sources, seen))


def report(path, rows, ids, scores, sources, seen, policy, novel=None, hours=None):
    """Use rows.npy positions as stable IDs and the tie-break order (day, file id)."""
    data = rows[ids]
    y = data['y']
    margin = abs(scores - policy['threshold'])
    boundary = policy['defer'][policy['primary']]['margin']
    deferred = margin <= boundary if boundary is not None else np.zeros(len(y), bool)
    status = np.where(y == 1, np.isin(data['source'], seen).astype('i1'), -1)
    fields = dict(row_id=ids.astype('<u4'), y=y, source=data['source'], category=data['category'],
                  attack_seen_status=status,
                  p_attack=scores, predicted_label=scores >= policy['threshold'],
                  confidence_score=margin, is_deferred=deferred)
    views = {'all': np.ones(len(ids), bool), 'without_attempted': data['category'] == -1}
    if novel is not None:
        fields['new_key'] = novel
        views['new_key'] = novel
        views['new_without_attempted'] = novel & views['without_attempted']
    np.savez_compressed(path, **fields)
    results = {key: evaluate(y[mask], scores[mask], ids[mask], data['source'][mask],
                             sources, seen, policy) for key, mask in views.items()}
    if hours is not None:
        total = np.bincount(hours, minlength=24)
        results['hourly_defer'] = {}
        for q, border in policy['defer'].items():
            active = margin <= border['margin'] if border['margin'] is not None else np.zeros(len(y), bool)
            counts = np.bincount(hours[active], minlength=24)
            results['hourly_defer'][q] = [
                dict(hour=i, n=int(n), deferred=int(k), rate=ratio(k, n))
                for i, (k, n) in enumerate(zip(counts, total))]
    return results
