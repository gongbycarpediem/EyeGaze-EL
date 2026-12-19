"""Batch-one eager timing with preloaded images and three cached observations."""
import time
import sys
import numpy as np
import torch
from replay_bundle import (SOURCE,ROOT,Data,load,save,SymSpec,SymLiquid,MotionSpec,MotionLiquid,
                            FusionSpec,Fusion,SEEDS,local32,features,boundary,second,compress)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    d=Data(SOURCE.resolve())
    from inference_cached_ssm import freeze_spatial_kernels
    w=torch.load(SOURCE/'experiments/ssm/best.pt',weights_only=True,map_location='cpu')
    net=d.f500.make('ssm').eval().cuda()
    net.load_state_dict(w['model'])
    net=freeze_spatial_kernels(net)
    plan=load(ROOT/'plan.json')
    group={'old6':[(ROOT.parent/'motion_runs','reflect4',MotionSpec,MotionLiquid),
                   (ROOT.parent/'symmetry_runs','plain_reflect4_fixed',SymSpec,SymLiquid)],
           'new6':[(ROOT,k,FusionSpec,Fusion) for k in plan['history']]}
    heads={}
    for tag,rows in group.items():
        heads[tag]=[]
        for p,name,S,C in rows:
            for s in SEEDS:
                w=torch.load(p/f'{name}_{s}'/'best.pt',map_location='cpu',weights_only=True)
                model=C(S(**w['spec'])).eval().cuda()
                model.load_state_dict(w['model'])
                assert model.spec.length==4
                heads[tag].append(model)
    inds=d.tr[(d.y['user'][d.tr]==1)&(d.y['eye'][d.tr]==0)][:80].numpy()
    assert len(inds)==80 and np.all(np.diff(d.y['index'][inds])==1)
    small=torch.from_numpy(np.load(SOURCE/'data/images96.npy',mmap_mode='r')[inds]).cuda()
    src=SOURCE.parent/'Eye_gaze_v0.9.499/data'
    with np.load(src/'full_training/user1_eye0.npz') as z:
        ids=np.flatnonzero(z['subject_role']=='train')[:80]
        assert np.array_equal(z['index'][ids],d.y['index'][inds])
    full=torch.from_numpy(np.load(src/'full_images/user1_eye0.npy',mmap_mode='r')[ids]).cuda()
    q0=d.mean[50:].cuda()
    q1=d.scale[50:].cuda()
    fx=torch.zeros(1,3,dtype=torch.long,device='cuda')
    active=torch.ones(1,4,dtype=torch.bool,device='cuda')
    dt=torch.tensor([[0.,1.,1.,1.]],device='cuda')
    compare='--compare' in sys.argv
    tags=('old6','new6')
    if compare:
        best=load(ROOT/'results.json')['plan']['best_single']
        i=[f'{k}_{s}' for k in plan['history'] for s in SEEDS].index(best)
        heads['single']=[heads['new6'][i]]
        tags=('single','new6','single_graph','new6_graph')
    times={k:[] for k in tags}
    reference={}
    max_delta=0.
    for tag in (*tags,*reversed(tags)):
        hist=[]
        graph=None
        arm=tag.split('_')[0]
        def forward(args):
            z,c,p=args
            return torch.stack([h(z,c,dt,active,p,fx) for h in heads[arm]]).mean(0)
        for i in range(80):
            lo,im=small[i:i+1],full[i:i+1]
            torch.cuda.synchronize()
            t0=time.perf_counter_ns()
            o=net(lo.float()/255.)
            xy=o['center']
            x=torch.cat([xy.new_zeros(1,50),((o['quality'].softmax(-1)-q0)/q1).clamp(-10,10)],-1)
            if tag=='old6':
                p=local32(im[:,None],xy)
            else:
                f=features(im,xy)
                p=compress(second(im,xy,f),torch.cat([f[:,:60],boundary(im,xy,f)],1))
            hist=(hist+[(x,xy,p.float())])[-4:]
            if len(hist)<4:continue
            x,xy,p=(torch.stack(q,1) for q in zip(*hist))
            args=x,xy,p
            if tag.endswith('_graph'):
                if graph is None:
                    static=[a.clone() for a in args]
                    for _ in range(3): forward(static)
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured=forward(static)
                for a,b in zip(static,args):a.copy_(b)
                graph.replay()
                out=captured
            else:
                out=forward(args)
            torch.cuda.synchronize()
            elapsed=(time.perf_counter_ns()-t0)/1.e6
            if i>=16:times[tag].append(elapsed)
            assert out.isfinite().all()
            if compare:
                if (arm,i) in reference:
                    delta=(reference[(arm,i)]-out).abs().max().item()
                    max_delta=max(max_delta,delta)
                    assert delta<1.e-4
                else: reference[(arm,i)]=out.clone()
    result={tag:dict(n=len(t),p50_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),
                     observations_ms=t) for tag,t in times.items()}
    save(ROOT/('latency_compare.json' if compare else 'latency.json'),dict(gpu=torch.cuda.get_device_name(),batch=1,
        includes='One preloaded low-resolution and native frame through frozen backbone, optical features and heads to GPU center. Synchronized host timing. Optional CUDA graph covers only the heads.',
        max_graph_deviation_px=max_delta,
        excludes='Camera, decoding, resizing, transfers, downstream mapping. Inputs assume regular 40 ms.',
        test_opened=False,models=result))
    print({tag:(r['p50_ms'],r['p95_ms']) for tag,r in result.items()})


if __name__=='__main__': main()
