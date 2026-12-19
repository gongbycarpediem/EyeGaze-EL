"""Actual full-VAL E/I CUDA streaming; synchronous end-to-end frame timing."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, platform, subprocess, threading, time, msvcrt
import benchmark_full_streaming_cpu as base
import streaming_eye_tracker as rt
from prepare_full_training import read, save, stop, packet_index, DT
import numpy as np
import torch
import cv2

R = Path(__file__).resolve().parent
OUT = R / 'experiments/full_streaming_cuda'


def status(stage, **kw):
    save(R / 'experiments/full_streaming_cuda_status.json', dict(
        utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), stage=stage, **kw))


class SynchronizedTracker(rt.Tracker):
    def step(self, *args, **kwargs):
        result = super().step(*args, **kwargs)
        # Includes transfers, kernels and state resets in this frame's wall time.
        torch.cuda.synchronize(self.models.device)
        return result


def smi(query):
    try:
        return subprocess.check_output(['nvidia-smi', query, '--format=csv,noheader,nounits'],
                                       text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 'unavailable: ' + repr(exc)


def environment():
    paths = [R / x for x in [
        'streaming_eye_tracker.py', 'search_anchor_controller.py',
        'benchmark_full_streaming_cpu.py', 'benchmark_full_streaming_cuda.py',
        'context_model.py', 'train_full_hybrid_context_warm.py',
        'train_full_quality_local.py']]
    paths += [rt.hy.A / 'best.pt', rt.hy.OUT / 'best.pt',
              R / 'experiments/full_quality_gate_E_aligned/best.pt']
    return dict(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                platform=platform.platform(), python=platform.python_version(),
                torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), precision='FP32; TF32 disabled; no AMP',
                torch_threads=1, opencv_threads=1,
                device=smi('--query-gpu=name,driver_version,memory.total,utilization.gpu,memory.used'),
                compute_processes=smi('--query-compute-apps=pid,process_name,used_memory'),
                sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def audit(e, d, ev):
    role = d['subject_role'] == 'validation'
    readable = d.get('source_readable', np.ones(len(role), bool))
    rows = []
    for mode in ['E', 'I']:
        with np.load(OUT / f'{mode}_user{e["user"]}_eye{e["eye"]}.npz') as z:
            o = dict(z)
        accepted = role & readable & (o['quality_predicted'] == 0)
        p = packet_index(d['timestamp_us'], ev['t'], accepted, d['subject_role'], n=16)
        count = p['packet_count_since_reset']
        expected = np.zeros(len(role), bool)
        for first, end, *_ in p['packet_ranges']:
            for a in range(int(first), int(end)-1, 4):
                b = min(a+4, int(end)-1)
                expected[a+1:b+1] = count[a+1:b+1] > count[a]
        finite = np.isfinite(o['prediction_center_native']).all(1)
        np.testing.assert_array_equal(finite, expected)
        assert int(o['packets'].sum()) == int(p['packet_ranges'][:, 4].sum())
        assert np.isnan(o['prediction_center_native'][~accepted]).all()
        assert np.all(o['gaze_anchor'][finite] < np.flatnonzero(finite))
        assert np.all(o['gate_anchor'][role & readable] < np.flatnonzero(role & readable))
        assert np.isfinite(o['latency_ms'][role]).all()
        rows.append(dict(mode=mode, user=e['user'], eye=e['eye'], passed=True,
                         role_frames=int(role.sum()), complete_N16_packets=int(o['packets'].sum())))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'benchmark.lock').open('a+b')
    lock.write(b'0'); lock.flush(); lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    if (OUT / 'complete.json').exists():
        return
    assert read(R / 'experiments/streaming_runtime_preflight.json')['passed']
    assert read(R / 'experiments/full_context_gated_pipeline/complete.json')['full_VAL']
    stop()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    assert torch.cuda.is_available()
    env = environment()
    if (OUT / 'runtime_environment.json').exists():
        assert read(OUT / 'runtime_environment.json')['sha256'] == env['sha256']
    else:
        save(OUT / 'runtime_environment.json', env)
    base.OUT = OUT
    base.status = status
    base.rt.Tracker = SynchronizedTracker
    models = rt.Models('cuda')
    inventory = read(R / 'experiments/full_training_inventory.json')['entries']
    entries = [e for e in inventory if 'validation' in e['role_counts']]
    assert len(entries) == 8 and {e['user'] for e in entries} == {2, 21, 22, 23}
    metas = {(m['user'], m['eye']): m for m in read(rt.hy.OUT / 'cache_inventory.json')['entries']}

    # Warm kernels on actual TRAIN inputs, never discard measured VAL frames.
    warm = next(e for e in inventory if e['user'] == 10 and e['eye'] == 0)
    with np.load(warm['index']) as z:
        d = dict(z)
    images = np.load(warm['native_images'], mmap_mode='r')
    ev = np.memmap(warm['raw_event_file'], mode='r', dtype=DT, shape=(warm['raw_events'],))
    first = int(np.flatnonzero(d['subject_role'] == 'train')[0])
    for mode in ['E', 'I']:
        tracker = SynchronizedTracker(models, mode)
        cursor = int(np.searchsorted(ev['t'], d['timestamp_us'][first], side='right'))
        for i in range(first, first+24):
            end = int(np.searchsorted(ev['t'], d['timestamp_us'][i], side='right'))
            tracker.step(i, int(d['timestamp_us'][i]), images[i], ev[cursor:end], 'train', True)
            cursor = end
    torch.cuda.synchronize()
    del tracker, images, ev, d

    samples = []; finished = threading.Event()
    def sample():
        while not finished.is_set():
            samples.append(dict(utc=datetime.now(timezone.utc).isoformat(),
                                GPU_util_memory_power=smi('--query-gpu=utilization.gpu,memory.used,power.draw')))
            finished.wait(5)
    sampler = threading.Thread(target=sample, daemon=True); sampler.start()
    rows = []; checks = []
    try:
        for k, e in enumerate(entries):
            stop(); status('loading_stream', user=e['user'], eye=e['eye'], completed=len(rows))
            with np.load(e['index']) as z:
                d = dict(z)
            images = np.load(e['native_images'], mmap_mode='r')
            ev = np.memmap(e['raw_event_file'], mode='r', dtype=DT, shape=(e['raw_events'],))
            end = np.searchsorted(ev['t'], d['timestamp_us'], side='right')
            for mode in (['E', 'I'] if k % 2 == 0 else ['I', 'E']):
                torch.cuda.synchronize()
                rows.append(base.one(e, metas[(e['user'], e['eye'])], mode, models, images, d, ev, end))
            checks.extend(audit(e, d, ev))
            del images, ev
    finally:
        finished.set(); sampler.join(timeout=12)
        save(OUT / 'gpu_observations.json', dict(samples=samples, scope='Whole shared GPU observations; not per-process energy or guaranteed isolation.'))

    summary = {}
    for mode in ['E', 'I']:
        rs = [x for x in rows if x['mode'] == mode]; users = []; latencies = []
        for u in [2, 21, 22, 23]:
            es = [x for x in rs if x['user'] == u]
            total = lambda key: sum(x[key] for x in es)
            users.append(dict(user=u, reference_deg=total('reference_error_sum')/max(1, total('scored')),
                              nominal_deg=total('nominal_error_sum')/max(1, total('nominal_count')),
                              coverage=total('scored')/total('reference_valid')))
        for e in entries:
            with np.load(OUT / f'{mode}_user{e["user"]}_eye{e["eye"]}.npz') as z:
                latencies.extend(z['latency_ms'][z['role']])
        total = lambda key: sum(x[key] for x in rs)
        assert total('source_readable') == 41969 and total('role_frames') == 41970
        summary[mode] = dict(reference_deg=float(np.mean([u['reference_deg'] for u in users])),
                            nominal_deg=float(np.mean([u['nominal_deg'] for u in users])),
                            coverage=float(np.mean([u['coverage'] for u in users])),
                            invalid_outputs=total('invalid_outputs'), recovery_failed_runs=total('recovery_failed_runs'),
                            CNN_calls=total('CNN_calls'), MAC=total('MAC'), timed_seconds=total('timed_seconds'),
                            role_frames=total('role_frames'), per_user=users,
                            frame_mean_ms=float(np.mean(latencies)), frame_p50_ms=float(np.percentile(latencies,50)),
                            frame_p95_ms=float(np.percentile(latencies,95)), frame_p99_ms=float(np.percentile(latencies,99)))
    assert len(checks) == 16
    e, i = summary['E'], summary['I']
    result = dict(utc=datetime.now(timezone.utc).isoformat(), variants=summary, rows=rows,
                  full_runtime_invariants=checks, CUDA_speedup_E_over_I=e['timed_seconds']/i['timed_seconds'],
                  CUDA_time_reduction_percent=100*(1-i['timed_seconds']/e['timed_seconds']),
                  reference_change_deg=i['reference_deg']-e['reference_deg'],
                  nominal_change_deg=i['nominal_deg']-e['nominal_deg'],
                  ending_environment=environment(), test_opened=False,
                  scope='All 8 VAL streams; actual FP32 CUDA models and raw N16; per-frame synchronization; CPU preprocessing/transfers/gate/CNN/SNN/state included; file opening/index loading/PNG decoding/CAL mapping/scoring excluded. E/I order alternates across eyes. Current J pipeline completes before launch; other host/GPU activity recorded, not guaranteed isolated. Image-arrival queries. No GPU energy-savings claim.')
    save(OUT / 'complete.json', result)
    status('complete', streams=8, variants=2, speedup=result['CUDA_speedup_E_over_I'])
    print(json.dumps({k:result[k] for k in ['CUDA_speedup_E_over_I','CUDA_time_reduction_percent','reference_change_deg']}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        status('stopped' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        raise
