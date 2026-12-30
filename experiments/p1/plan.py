"""Validate the preregistered plan before any training or data loading."""
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import yaml

from .prepare import BASE, ROOT, check, digest, verify
from .splits import SPLITS

POLICY = ROOT / 'configs/stage1/training.yaml'
PLAN = ROOT / 'knowledge/p1/run_plan.csv'


def load_plan():
    config = yaml.safe_load(POLICY.read_text(encoding='utf8'))
    meta, splits = verify(BASE), verify(SPLITS)
    check(digest(BASE / 'manifest.json') == config['data_manifest_sha256'] == splits['base_manifest'],
          'Wrong data manifest')
    check(digest(SPLITS / 'manifest.json') == config['split_manifest_sha256'], 'Wrong split manifest')
    check(config['features'] == len(meta['features']) and config['positive_label'] == 1
          and config['cohort'] == 'd1', 'Unsupported data configuration')
    fit = config['fit']
    check(not config['optional_search']['enabled'], 'Search is outside the main experiment')
    check(fit['parallel_runs'] == 1 and not any(fit[k] for k in (
        'class_weight', 'resampling', 'calibration', 'early_stopping', 'refit_with_validation')),
        'Only the approved fixed-setting policy is supported')
    scenarios = config['scenarios']
    expected = set()
    for scenario, spec in scenarios.items():
        if scenario == 's1a':
            names = [f's1a-{i}' for i in spec['split_seeds']]
        elif scenario == 's2a':
            names = ['s2a']
        else:
            names = [k for k in splits['folds'] if k.startswith('s3-')]
        expected.update((name, model, seed) for name in names
                        for model in config['models'] for seed in spec['model_seeds'])
    with PLAN.open(encoding='utf8', newline='') as f:
        jobs = list(csv.DictReader(f))
    policy_hash = digest(POLICY)
    for order, job in enumerate(jobs, 1):
        split, name, seed = job['split_id'], job['model'], int(job['model_seed'])
        key = (split, name, seed)
        check(key in expected, f'Duplicate or invalid job: {key}')
        expected.remove(key)
        fold = splits['folds'][split]
        check(job['status'] == 'planned' and int(job['order']) == order and
              job['plan_id'] == f'{split}_{name}_m{seed}', 'Invalid plan ID or order')
        check(job['policy_sha256'] == policy_hash and
              job['split_sha256'] == splits['hashes'][split+'.npy'], 'Plan hash mismatch')
        check(job['split_seed'] == ('' if fold['seed'] is None else str(fold['seed'])) and
              job['held_out'] == (fold['held_out'] or ''), 'Split metadata mismatch')
        check(job['subset'] == (scenarios['s2a']['evaluation_subset'] if split == 's2a' else ''),
              'Wrong secondary cohort')
        for role in ('train', 'validation', 'test'):
            check(int(job[role+'_n']) == sum(fold['d1'][role]), 'Wrong sample count')
    check(not expected and len(jobs) == 300, 'Incomplete run plan')
    return config, jobs, meta


def identity():
    packages = ['numpy', 'scipy', 'torch', 'scikit-learn', 'lightgbm', 'xgboost',
                'rtdl-revisiting-models', 'joblib', 'threadpoolctl', 'PyYAML', 'psutil', 'filelock']
    source = sorted(Path(__file__).parent.glob('*.py')) + [ROOT / 'experiments/p0/audit.py']
    import torch
    info = dict(policy=digest(POLICY), plan=digest(PLAN),
                code={p.relative_to(ROOT).as_posix(): digest(p) for p in source},
                packages={name: version(name) for name in packages},
                python=platform.python_version(), os=platform.platform(), cpu=platform.processor(),
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                cuda=torch.version.cuda)
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return key, info
