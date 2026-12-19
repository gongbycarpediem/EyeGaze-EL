"""Wait without allocating CUDA, then profile complete VAL E/I inference."""
from pathlib import Path
from datetime import datetime, timezone
import json, os, sys, time, subprocess, msvcrt

R = Path(__file__).resolve().parent
OUT = R / 'experiments/streaming_cuda_pipeline'


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def status(stage, **kw):
    save(R / 'experiments/streaming_cuda_pipeline_status.json', dict(
        utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), stage=stage, **kw))


def stop():
    for root in [R, R.parent, R.parent/'Eye_gaze_v0.9.498', R.parent/'Eye_gaze_v0.9.14']:
        for name in ['STOP', 'STOP.txt', 'STOP_TRAINING', 'STOP_TRAINING.txt']:
            if (root/name).exists():
                raise KeyboardInterrupt(str(root/name))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/'pipeline.lock').open('a+b')
    lock.write(b'0'); lock.flush(); lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    done = R/'experiments/full_streaming_cuda/complete.json'
    if done.exists():
        status('complete', already_complete=True)
        return
    while not (R/'experiments/full_context_gated_pipeline/complete.json').exists():
        stop()
        p = R/'experiments/full_context_gated_pipeline_status.json'
        state = json.loads(p.read_text(encoding='utf-8-sig'))
        if state['stage'] in ('failed', 'stopped'):
            raise RuntimeError('J prerequisite did not complete: '+repr(state))
        status('waiting_for_J_no_CUDA', prerequisite_phase=state.get('phase'))
        time.sleep(30)
    stop()
    with (OUT/'benchmark.stdout.log').open('a',encoding='utf-8') as out, (OUT/'benchmark.stderr.log').open('a',encoding='utf-8') as err:
        child = subprocess.Popen([sys.executable,'-B','-u',str(R/'benchmark_full_streaming_cuda.py')],
                                 cwd=R, stdout=out, stderr=err,
                                 creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        status('running', child_pid=child.pid)
        code = child.wait()
    if code or not done.exists():
        raise RuntimeError(f'CUDA benchmark failed rc={code}')
    save(OUT/'complete.json', dict(utc=datetime.now(timezone.utc).isoformat(), full_VAL=True, test_opened=False))
    status('complete')


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        status('stopped' if isinstance(exc,KeyboardInterrupt) else 'failed', error=repr(exc))
        raise
