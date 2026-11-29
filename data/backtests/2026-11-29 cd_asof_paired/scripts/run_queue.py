"""Run the pre-registered job list with N workers at nice 19, never starting a job 15:35-17:45 on weekdays; resumable
(skips finished jobs). Usage: HYBRIDRL_ROOT=<live repo> DATABASE_URL=... python run_queue.py [--workers 2]"""
import argparse, itertools, os, subprocess, sys, threading, time
from datetime import datetime, time as dtime
from pathlib import Path
HERE = Path(__file__).resolve().parent; CODE = HERE.parents[3]
OUT = CODE / 'data' / 'research_models' / '2026-11-29_cd_asof_paired'; LOGS = OUT / 'logs'
WINDOW = (dtime(15, 35), dtime(17, 45))


def jobs():
    for seed in (0, 1, 2):
        for preset in ('d1', 'd2', 'd3', 'c1', 'c2'):
            for arm in (('O', 'N', 'NV') if preset[0] == 'd' else ('O', 'N')):
                yield preset, arm, seed


def in_window(now=None):
    now = now or datetime.now()
    return now.weekday() < 5 and WINDOW[0] <= now.time() < WINDOW[1]


def worker(q, lock):
    while True:
        with lock:
            if not q: return
            preset, arm, seed = q.pop(0)
        tag = f"{preset}_{arm}_seed{seed}"
        if (OUT / f"{tag}.json").exists(): continue
        while in_window():
            time.sleep(60)
        with open(LOGS / f"{tag}.log", 'w') as log:
            subprocess.run(['nice', '-n', '19', sys.executable, str(HERE / 'run_arm.py'), preset, arm, str(seed)],
                           stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'WF_THREADS': '2'})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    q, lock = list(jobs()), threading.Lock()
    ts = [threading.Thread(target=worker, args=(q, lock)) for _ in range(a.workers)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print('QUEUE DONE', flush=True)
