"""Validate an acquisition sidecar. Physical display timing and hardware sync remain separate checks."""
from pathlib import Path
import math,csv,json,argparse
from hook import FIELDS,SCHEMA,REQUIRED
def rows(root,key):
    with (root/(key+'.csv')).open(encoding='utf-8-sig') as f:
        d=csv.DictReader(f)
        if d.fieldnames!=FIELDS[key].split(','):raise ValueError('unexpected header '+key)
        return list(d)
def check(root):
    root=Path(root);meta=json.loads((root/'meta.json').read_text(encoding='utf-8'))
    if meta.get('schema')!=SCHEMA or set(REQUIRED)-meta.keys():raise ValueError('metadata')
    warnings=[]
    if not (root/'COMPLETE').exists():warnings.append('unfinished')
    for k in ('camera_intrinsics','eye_to_camera','polarity_map','event_settings','eye_origin_mm'):
        if not meta[k]:warnings.append('missing_'+k)
    pres=rows(root,'presentation');sync=rows(root,'sync');labels=rows(root,'pupil')
    def monotone(vals,field):
        if any(a>=b for a,b in zip(vals,vals[1:])):raise ValueError(field+' not strictly increasing')
    if not pres:raise ValueError('missing presentation')
    frames=[q['frame_id'] for q in pres]
    if len(set(frames))!=len(frames):raise ValueError('duplicate frame')
    monotone([int(q['sequence']) for q in pres],'sequence')
    monotone([int(q['submit_ns']) for q in pres],'submit_ns')
    actual=[int(q['present_ns']) for q in pres if q['present_ns']]
    monotone(actual,'present_ns')
    if len(actual)<len(pres):warnings.append('physical_display_onset_incomplete')
    if any(abs(float(q[axis]))>float(meta['screen_mm'][j])/2 for j,axis in enumerate(['x_mm','y_mm']) for q in pres):
        raise ValueError('target beyond screen')
    if len({q['stimulus_id'] for q in pres if q['kind']=='calibration'})<9:warnings.append('incomplete_calibration')
    if not any(q['kind']=='check' for q in pres):warnings.append('missing_independent_check')
    if not labels:warnings.append('no_annotations_yet')
    if len(set(q['observation_id'] for q in labels))!=len(labels):raise ValueError('duplicate observation id')
    for q in labels:
        if q['frame_id'] and q['frame_id'] not in frames:raise ValueError('unknown stimulus frame id')
        if not int(q['start_us'])<=int(q['device_us'])<=int(q['end_us']):raise ValueError('time outside window')
        if q['valid'] not in ('0','1') or q['blink'] not in ('0','1',''):raise ValueError('invalid observation flag')
        if q['method'] not in ('manual','held','linear','smooth','independent','invalid'):raise ValueError('label method')
        for prefix in ['raw','corrected']:
            xy=[q[prefix+'_'+k] for k in 'xy']
            if any(xy) and not all(xy):raise ValueError('incomplete coordinate')
            if all(xy) and any(not 0<=float(v)<float(sz) for v,sz in zip(xy,meta['sensor_size'])):raise ValueError('pupil outside sensor')
        if q['valid']=='1' and not (q['raw_x'] or q['corrected_x']):raise ValueError('no usable pupil')
    if not rows(root,'reference'):warnings.append('no_independent_gaze_reference')
    if not rows(root,'pose'):warnings.append('no_head_pose')
    d=[float(q['device_us']) for q in sync];h=[float(q['host_ns']) for q in sync]
    monotone(d,'device_us');monotone(h,'host_ns')
    mapping=None
    if len(sync)<3:warnings.append('insufficient_clock_pulses')
    else:
        xm=sum(d)/len(d);ym=sum(h)/len(h)
        slope=sum((x-xm)*(z-ym) for x,z in zip(d,h))/sum((x-xm)**2 for x in d)
        b=ym-slope*xm
        mx=max(abs(z-slope*x-b) for x,z in zip(d,h))/1e6
        mapping=dict(ns_per_device_us=slope,intercept_ns=b,drift_ppm=(slope/1000-1)*1e6,max_residual_ms=mx)
        if mx>2:warnings.append('clock_fit_over_2ms')
        if any(q['source'] not in ('photodiode','hardware_pulse') for q in sync):warnings.append('unverified_sync_source')
        if h[0]>int(pres[0]['submit_ns']) or h[-1]<int(pres[-1]['submit_ns']):warnings.append('sync_not_bracketing_trial')
    return dict(frames=len(pres),labels=len(labels),mapping=mapping,warnings=warnings)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('sidecar');print(json.dumps(check(ap.parse_args().sidecar),indent=2))
