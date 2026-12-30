"""Explicit P1 phases. With no arguments only check the plan."""
import argparse
import csv
import json
import time
from functools import lru_cache

import numpy as np
from filelock import FileLock
from threadpoolctl import threadpool_limits

from . import artifacts, metrics, models
from .benchmark import benchmark, select
from .dataset import load_partition
from .plan import PLAN, POLICY, identity, load_plan
from .prepare import BASE, ROOT, check, digest
from .splits import ROLES, SPLITS
from .summary import summarize


def details(folder):
    return artifacts.read(folder / 'run.json')['details']


def required(path, parent=None):
    found = artifacts.latest(path, parent)
    check(found is not None, f'Missing or invalid prerequisite: {path}')
    return found


def progress(folder, **event):
    with (folder / 'epochs.jsonl').open('a', encoding='utf8') as log:
        log.write(json.dumps(event) + '\n')
    artifacts.publish(folder / 'progress.json', event)


class Runner:
    def __init__(self, root, config, jobs, meta):
        self.root = root
        self.cfg = config
        self.jobs = jobs
        self.meta = meta
        self.rows = np.load(BASE / 'rows.npy', mmap_mode='r', allow_pickle=False)
        self.development = [j for j in jobs if j['split_id'] == 's2a']
        self.evaluation = config['evaluation']
        self.data = lru_cache(maxsize=3)(self._load)
        self.frozen = False

    def _load(self, split, role):
        check(self.frozen or (split == 's2a' and role in ('train', 'validation')),
              'Freeze S2-A before accessing other cohorts or Test')
        hourly = split == 's2a' and role != 'train'
        x, y, ids, *extra = load_partition(split, role, include_hours=hourly)
        vector = np.load(SPLITS / (split + '.npy'), allow_pickle=False)
        check(np.array_equal(ids, np.flatnonzero(vector == ROLES.index(role))) and
              np.array_equal(y, self.rows['y'][ids]), 'Misaligned rows')
        check(np.isfinite(x).all() and x.shape == (len(y), self.cfg['features']), 'Invalid inputs')
        return x, y, ids, extra[0] if hourly else None

    def directory(self, job):
        return self.root / job['plan_id']

    def train(self, job, directory, folder, spec):
        seed, name = int(job['model_seed']), job['model']
        threads = self.cfg['fit']['training_threads']
        x, y, ids, _ = self.data(job['split_id'], 'train')
        resumed = artifacts.resume_epoch(directory) if name == models.FT else None
        start = time.perf_counter()
        with threadpool_limits(limits=threads):
            predictor = models.fit(x, y, name, spec, seed, threads, folder, resumed,
                                   lambda **event: progress(folder, **event))
            elapsed = time.perf_counter() - start
            probe = x[:256]
            before = predictor.predict(probe)
            predictor.save(folder)
            iterations = getattr(predictor.model, 'n_iter_', None)
            del predictor
            reloaded = models.Predictor.load(folder)
            np.testing.assert_allclose(before, reloaded.predict(probe), rtol=1e-5, atol=1e-7)
        seen = np.unique(self.rows['source'][ids[y == 1]]).tolist()
        return dict(training_s=elapsed, train_n=len(y), model=spec, features=self.meta['features'],
                    architecture=models.architecture(spec['params']['n_blocks']) if name == models.FT else None,
                    seen=seen, resumed_from=resumed.parent.name if resumed else None,
                    iterations=np.asarray(iterations).tolist() if iterations is not None else None,
                    model_bytes=sum(p.stat().st_size for p in folder.iterdir()
                                    if p.name in ('weights.pt', 'model.joblib')))

    def score(self, job, folder, trained, validation=None):
        role = 'validation' if validation is None else 'test'
        x, y, ids, hours = self.data(job['split_id'], role)
        start = time.perf_counter()
        model = models.Predictor.load(trained)
        loaded = time.perf_counter()
        with threadpool_limits(limits=self.cfg['fit']['training_threads']):
            scores = model.predict(x)
        predicted = time.perf_counter()
        policy = (metrics.operating_points(y, scores, self.evaluation) if validation is None
                  else artifacts.read(validation / 'policy.json'))
        artifacts.publish(folder / 'policy.json', policy)
        novel = None
        if job['subset']:
            vector = np.load(SPLITS / (job['subset']+'.npy'), allow_pickle=False)
            novel = vector[ids] == ROLES.index(role)
            check(np.array_equal(ids[novel], np.flatnonzero(vector == ROLES.index(role))),
                  'Unexpected secondary cohort')
        result = metrics.report(folder / 'predictions.npz', self.rows, ids, scores, self.meta['sources'],
                                details(trained)['seen'], policy, novel, hours)
        artifacts.publish(folder / 'metrics.json', result)
        return dict(role=role, checkpoint=trained.name, load_s=loaded-start, predict_s=predicted-loaded,
                    metrics_and_save_s=time.perf_counter()-predicted, fixed=result['all']['fixed'])

    def develop(self, job):
        check(self.frozen or job['split_id'] == 's2a', 'Freeze selection before other scenarios')
        directory = self.directory(job)
        spec = self.cfg['models'][job['model']]
        gpu = job['model'] == models.FT
        training = directory / 'train'
        trained = artifacts.execute(training, job,
            lambda folder: self.train(job, training, folder, spec), gpu=gpu)
        validation = artifacts.execute(directory / 'validation', job,
            lambda folder: self.score(job, folder, trained), parent=trained.name, gpu=gpu)
        return trained, validation

    def existing(self, job):
        directory = self.directory(job)
        trained = required(directory / 'train')
        return trained, required(directory / 'validation', trained.name)

    def timing(self, jobs, role, gpu):
        """Rotate order within each model seed. Sessions are independently resumable."""
        check(role == 'validation' or (role == 'test' and self.frozen), 'Test timing locked')
        for session in range(self.evaluation['sessions']):
            for seed in sorted({j['model_seed'] for j in jobs}):
                group = [j for j in jobs if j['model_seed'] == seed]
                shift = session % len(group)
                for job in group[shift:] + group[:shift]:
                    if gpu and job['model'] != models.FT:
                        continue
                    trained, val = self.existing(job)
                    if role == 'test':
                        required(self.directory(job) / 'test', val.name)
                    name = f"{role}-{'gpu' if gpu else 'cpu'}-{session+1}"
                    def measure(folder):
                        x, _, ids, _ = self.data(job['split_id'], role)
                        return benchmark(folder, trained, x, ids, self.evaluation, cpu=not gpu)
                    artifacts.execute(self.directory(job) / name, job, measure,
                                      parent=trained.name, gpu=gpu)

    def freeze(self, create=False):
        self.frozen = False
        results = {name: [] for name in self.cfg['models']}
        runs = {}
        for job in self.development:
            trained, val = self.existing(job)
            sessions = [required(self.directory(job) / f'validation-cpu-{i+1}', trained.name)
                        for i in range(self.evaluation['sessions'])]
            times = [details(s)['pipeline']['p95_ms'] for s in sessions]
            results[job['model']].append(dict(details(val)['fixed'], sessions=times))
            runs[job['plan_id']] = dict(train=trained.name, validation=val.name,
                                        sessions=[s.name for s in sessions],
                                        manifests=[digest(p / 'complete.json') for p in [trained, val, *sessions]])
        decision = select(results, self.cfg['selection'])
        handoff = self.cfg['scenarios']['s2a']['handoff_seed']
        plan_id = f"s2a_{decision['selected']}_m{handoff}"
        policy = self.root / plan_id / 'validation' / runs[plan_id]['validation'] / 'policy.json'
        snapshot = dict(decision=decision, plan_id=plan_id, policy=artifacts.read(policy),
                        runs=runs, identity=self.root.name, features=self.meta['features'])
        path = self.root / 'freeze.json'
        if create and not path.exists():
            artifacts.publish(path, snapshot)
        check(path.exists() and artifacts.read(path) == snapshot, 'Missing or outdated selection freeze')
        self.frozen = True
        return snapshot

    def evaluate(self, job):
        check(self.frozen, 'Freeze validation selection before test access')
        if job['split_id'] == 's2a':
            trained, val = self.existing(job)
        else:
            trained, val = self.develop(job)
        return artifacts.execute(self.directory(job) / 'test', job,
            lambda folder: self.score(job, folder, trained, val),
            parent=val.name, gpu=job['model'] == models.FT)

    def summarize(self):
        check(self.frozen, 'Test summary locked')
        sources = {}

        def records():
            for job in self.jobs:
                _, val = self.existing(job)
                result = required(self.directory(job) / 'test', val.name)
                sources[job['plan_id']] = dict(run_id=result.name, manifest=digest(result / 'complete.json'))
                yield job, artifacts.read(result / 'metrics.json')

        report = summarize(records(), self.cfg['selection']['reference'])
        report.update(sources=sources, freeze=digest(self.root / 'freeze.json'))
        artifacts.publish(self.root / 'summary.json', report)

    def status(self):
        summary = []
        for job in self.jobs:
            directory = self.directory(job)
            state = dict(plan_id=job['plan_id'], status='planned')
            parent = None
            for role in ('train', 'validation', 'test'):
                if role == 'test' and not self.frozen:
                    break
                path = directory / role
                attempt = artifacts.latest(path, parent)
                if not attempt:
                    if path.exists():
                        state['status'] = role + '_incomplete'
                    break
                parent = attempt.name
                state[role + '_id'] = parent
                state['status'] = role + '_complete'
                if role != 'train':
                    state.update({role+'_'+k: v for k, v in details(attempt)['fixed'].items()})
            summary.append(state)
        fields = list(dict.fromkeys(key for row in summary for key in row))
        temp = self.root / 'status.tmp'
        with temp.open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summary)
        temp.replace(self.root / 'status.csv')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', nargs='?', default='plan',
                        choices=['plan', 'develop', 'benchmark', 'freeze', 'evaluate', 'benchmark-test',
                                 'status', 'summarize'])
    parser.add_argument('--plan-id', action='append', help='Exact plan ID. Repeatable.')
    parser.add_argument('--scenario', choices=['s1a', 's2a', 's3'])
    parser.add_argument('--limit', type=int, help='First N matching plans, including cached plans')
    parser.add_argument('--gpu', action='store_true', help='Separate GPU benchmark for FT-Transformer')
    args = parser.parse_args(argv)
    cfg, jobs, meta = load_plan()
    if args.phase in ('freeze', 'status', 'summarize') and (args.plan_id or args.scenario or args.limit is not None):
        parser.error('This phase covers the whole plan')
    if args.gpu and not args.phase.startswith('benchmark'):
        parser.error('--gpu is only for benchmarks')
    selected = jobs
    if args.phase in ('develop', 'benchmark'):
        selected = [j for j in selected if j['split_id'] == 's2a']
    if args.scenario:
        selected = [j for j in selected if j['split_id'].split('-')[0] == args.scenario]
    if args.gpu:
        selected = [j for j in selected if j['model'] == models.FT]
    if args.plan_id:
        selected = [j for j in selected if j['plan_id'] in args.plan_id]
        if {j['plan_id'] for j in selected} != set(args.plan_id):
            parser.error('Unknown plan ID or incompatible phase/filter')
    if not selected or (args.limit is not None and args.limit <= 0):
        parser.error('Empty selection or invalid limit')
    selected = selected[:args.limit]
    print(f'{args.phase}: {len(selected)} plans, {selected[0]["plan_id"]} ... {selected[-1]["plan_id"]}')
    if args.phase == 'plan':
        return
    key, environment = identity()
    root = ROOT / 'results/p1/main' / key
    root.mkdir(parents=True, exist_ok=True)
    print(root)
    with FileLock(str(root.parent / 'runner.lock'), timeout=0):
        for source in (POLICY, PLAN):
            copy = root / source.name
            if not copy.exists():
                temp = copy.with_suffix('.tmp')
                temp.write_bytes(source.read_bytes())
                temp.replace(copy)
            check(digest(copy) == digest(source), 'Changed batch settings')
        if not (root / 'environment.json').exists():
            artifacts.publish(root / 'environment.json', environment)
        check(artifacts.read(root / 'environment.json') == environment, 'Changed batch metadata')
        runner = Runner(root, cfg, jobs, meta)
        if args.phase == 'develop':
            for job in selected:
                runner.develop(job)
        elif args.phase == 'benchmark':
            runner.timing(selected, 'validation', args.gpu)
        elif args.phase == 'freeze':
            print(runner.freeze(create=True)['decision'])
        elif args.phase == 'status':
            if (root / 'freeze.json').exists():
                runner.freeze()
            runner.status()
        else:
            check((root / 'freeze.json').exists(), 'Freeze validation selection before test access')
            runner.freeze()
            if args.phase == 'benchmark-test':
                runner.timing(selected, 'test', args.gpu)
            elif args.phase == 'summarize':
                runner.summarize()
            else:
                for job in selected:
                    runner.evaluate(job)


if __name__ == '__main__':
    main()
