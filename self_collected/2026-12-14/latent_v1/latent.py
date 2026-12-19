"""Training-only generalized EM. A latent gaze trajectory, a switching reliability chain
and a separate stimulus-time offset per recording. Does not estimate absolute true gaze."""
import sys
sys.path.append('F:/Programs/Eye_gaze/Eye_gaze_v0.9.12/deps')
from scipy.linalg import solveh_banded
from common import *
DELAY=np.arange(0,451,15) # effective latency, device + display + tracking, not identifiable separately
NAMES=['track','off_target','blink_like','annotation']
def posterior(logp,dt):
    # Continuous-time reset to the base rate. Large gaps start a fresh chain.
    prior=np.array([.888,.065,.017,.030])
    n=len(dt);a=np.empty_like(logp);b=np.ones_like(a)
    surv=np.where(dt>.095,0.,np.exp(-dt/.059))
    M=surv[:,None,None]*np.eye(4)+(1-surv[:,None,None])*prior[None,None,:]
    e=np.exp(logp-logp.max(1,keepdims=True))
    a[0]=e[0]*prior;a[0]/=a[0].sum()
    for i in range(1,n):
        v=(a[i-1]@M[i])*e[i];a[i]=v/v.sum()
    for i in range(n-2,-1,-1):
        v=M[i+1]@(b[i+1]*e[i+1]);b[i]=v/v.sum()
    prob=a*b
    return prob/prob.sum(1,keepdims=True)
def smooth(dt,precision,rhs):
    # Integrated velocity prior, v_t=(x_t-x_{t-1})/dt. Solve the exact Gaussian
    # MAP trajectory for the conditional precisions with a pentadiagonal factor.
    n=len(dt);band=np.zeros((3,n));band[0]=precision
    dv=dt[1:]
    first=np.where(dv>.095,0.,1/(.18+165*dv)**2)
    band[0,1:]+=first;band[0,:-1]+=first;band[1,:-1]-=first
    l,r=dv[:-1],dv[1:]
    w=np.where(np.maximum(l,r)>.095,0.,1/(19+180*np.sqrt((l+r)/2))**2)
    a=1/l;b=-1/l-1/r;c=1/r
    band[0,:-2]+=w*a*a;band[0,1:-1]+=w*b*b;band[0,2:]+=w*c*c
    band[1,:-2]+=w*a*b;band[1,1:-1]+=w*b*c;band[2,:-2]+=w*a*c
    return solveh_banded(band,rhs,lower=True,check_finite=True)
def target_cost(g,targets,good,pr):
    # Missing pairs have a finite cost and cannot win by dropping endpoints.
    d2=((targets-g[None])**2).sum(2)
    return (np.where(good,d2,2*12**2)*pr).sum(1)/max(pr.sum(),1.)
def prepare():
    x,r,t,y=capture();cs=cams(r,y);obs=[]
    with zipfile.ZipFile(S/'archives/success.zip') as z:
        for i in TRAIN:
            ix=np.flatnonzero(r==i);p=f'success/record_{i:03d}/'
            a=metadata(z,i);uid=int(a['subject'])
            rows=tab(z,p+'presentation')
            ss=np.array([int(h['submit_after_ns']) for h in rows],dtype='i8')
            stim=np.array([[float(h['yaw_deg']),float(h['pitch_deg'])] for h in rows])
            base=json.loads(z.read(p+'speck_timing.json'))['stopwatch_start_host_estimate_ns']
            ind=np.searchsorted(ss,int(base)+t[ix][None,:]*1000-DELAY[:,None]*1000000,'right')-1
            good=ind>=0
            xy=y[ix].astype(float)
            sm=np.loadtxt(z.open(p+'events_manual_pupil_sliding_smooth_245ms.csv'),skiprows=1,delimiter=',')
            h=np.searchsorted(sm[:,1],t[ix])
            np.testing.assert_array_equal(sm[h,1],t[ix]);np.testing.assert_array_equal(sm[h,4:6].astype('f'),y[ix])
            sy=sm[h,6:8]
            med=np.median(np.stack([np.vstack((xy[:1],xy[:-1])),xy,np.vstack((xy[1:],xy[-1:]))]),axis=0)
            # Local disagreement is a reliability cue, not an independent measurement.
            diff=np.linalg.norm(xy-sy,axis=1);spike=np.linalg.norm(xy-med,axis=1)
            seed=np.where((spike>2)[:,None],med,xy)
            c=cs[ix[0]]
            g0=optical(seed,c);dt=np.r_[.01,np.diff(t[ix])*1e-6]
            v=x[ix,:2].astype(float).sum(1)
            count=v.sum((1,2));sites=(v>0).sum((1,2))
            # Weak blink evidence: broad transient bursts or very low signal. Causal trailing window.
            medc=max(np.median(count),1);meds=max(1,np.median(sites))
            burst=np.minimum(count/medc,sites/meds*1.48)
            blink=np.maximum((burst-2.35)*3.7,(.46-count/medc)*15).clip(-7,10)
            suspect=np.maximum((spike-1.9)*2,(diff-3.2)*1.3).clip(-6,9)
            sigma=(.8+.35*np.minimum(diff,4))*np.clip(30/c[2],.7,1.4)
            item=dict(record=i,subject=uid,idx=ix,t=t[ix],dt=dt,c=c,z=optical(xy,c),raw=xy,
                      init=g0,sigma=sigma,targets=stim[ind.clip(0)],good=good,blink=blink,artifact=suspect,
                      lag=10,G=g0.copy(),prob=np.zeros((len(ix),4)),valid=sm[h,8])
            obs.append(item)
    return obs
def emissions(o,k):
    i=o['lag'];g=o['G'];err=np.sum((g-o['z']-k)**2,1)
    goal=np.sum((g-o['targets'][i])**2,1)
    ps=o['sigma'][:,None]**2*np.array([1.,1.,14**2,12**2])
    ts=np.array([5.5,17.,17.,17.])**2
    # The weak target is informative only in the tracking regime.
    ll=-np.log(ps)-.5*err[:,None]/ps
    ll+=np.where(o['good'][i,:,None],-np.log(ts)-.5*goal[:,None]/ts,0.)
    ll[:,2]+=o['blink']+6.8
    ll[:,3]+=o['artifact']+6.2
    return ll
def fit(obs,iterations=10):
    bias={uid:np.zeros(2) for uid in set(o['subject'] for o in obs)}
    hist=[]
    for it in range(iterations):
        change=[];shifts=0
        for o in obs:
            k=bias[o['subject']]
            if it==0:
                o['lag']=int(np.argmin(target_cost(o['G'],o['targets'],o['good'],np.ones(len(o['idx'])))+.00007*(DELAY-150)**2))
            prob=o['prob']=posterior(emissions(o,k),o['dt'])
            # Conditional maximizers of expected complete log density, fixing the other blocks.
            wp=(prob@np.array([1.,1.,1/196,1/144]))/(o['sigma']**2)
            i=o['lag'];wt=prob[:,0]*o['good'][i]/5.5**2
            mu=(o['z']+k)*wp[:,None]+wt[:,None]*o['targets'][i]
            g=smooth(o['dt'],wp+wt,mu)
            change.append(np.abs(g-o['G']).mean())
            cost=target_cost(g,o['targets'],o['good'],prob[:,0])+.00007*(DELAY-150)**2
            j=int(cost.argmin())
            shifts+=int(i!=j);o.update(G=g,lag=j,cost=cost,wp=wp)
        # Profile out the common translation of gaze and bias. The smoothness and
        # optical residuals are invariant under this joint translation for each subject.
        for uid,k in bias.items():
            members=[o for o in obs if o['subject']==uid]
            num=-k/3**2;den=1/3**2
            for o in members:
                i=o['lag'];w=o['prob'][:,0]*o['good'][i]*np.minimum(o['dt'],.02)/(.08*5.5**2)
                num=num+(w[:,None]*(o['targets'][i]-o['G'])).sum(0)
                den+=w.sum()
            step=np.clip(k+num/den,-5,5)-k
            bias[uid]=k+step
            for o in members:o['G']+=step
        hist.append(dict(iteration=it+1,mean_state_change_before_bias_deg=np.mean(change),lag_updates=shifts,
                         bias_deg={str(uid):v.tolist() for uid,v in bias.items()}))
        print(hist[-1],flush=True)
    return bias,hist
def main():
    obs=prepare();bias,hist=fit(obs)
    rows=[];pieces=[];lags=[]
    for o in obs:
        k=bias[o['subject']];p=posterior(emissions(o,k),o['dt']);g=o['G'];s=o['lag']
        # Off-target is a valid eye movement. Exclude its frame from weakly supervised training,
        # never from real evaluation. No hypothetical blink annotation is treated as truth.
        reject=(p[:,1:]>.5).any(1)|(p[:,0]<.4)
        weight=np.where(reject,0.,p[:,0])
        y=project(g-k,o['c'])
        y=np.clip(y,0,127)
        pieces.append(dict(idx=o['idx'],device_us=o['t'],record=np.full(len(p),o['record']),
                    subject=np.full(len(p),o['subject']),gaze=g,center=y,post=p,weight=weight,lag_ms=np.full(len(p),DELAY[s])))
        rows.append(dict(record=o['record'],subject=o['subject'],n=len(p),delay_ms=DELAY[s],
            excluded=int(reject.sum()),**{name:int((p[:,j]>.5).sum()) for j,name in enumerate(NAMES)},
            mean_target_weight=weight.mean(),boundary=int(s in [0,len(DELAY)-1]),
            center_delta_px=np.linalg.norm(y-o['raw'],axis=1).mean()))
        for lag,cost in zip(DELAY,o['cost']):lags.append(dict(record=o['record'],delay_ms=lag,penalized_cost=cost))
    out={key:np.concatenate([o[key] for o in pieces]) for key in pieces[0]}
    assert np.allclose(out['post'].sum(1),1) and np.isfinite(out['gaze']).all()
    assert len(out['idx'])==30922 and set(out['record'])==set(TRAIN)
    np.savez_compressed(DATA/'posterior.npz',**out)
    dump(DATA/'em.json',dict(bias_deg={str(k):v for k,v in bias.items()},trace=hist,states=NAMES))
    savecsv(DATA/'em_by_record.csv',rows);savecsv(DATA/'lag_profile.csv',lags)
    print('retained',int((out['weight']>0).sum()),'states',np.bincount(out['post'].argmax(1)),flush=True)
if __name__=='__main__':main()
