"""Compact offline 128x128 left eye laboratory. Reads only the training-derived profile."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from render.analytic_eye import (EYEBALL_R_MM,PUPIL_R_MM,ALBEDO_IRIS,ALBEDO_PUPIL,ALBEDO_SCLERA,ALBEDO_SKIN)
IRIS=ROOT/'assets/community_characters/digital_emily2/original/Textures/Color_raw/Eye_Inner_Iris_Color_01.png'
def texture():
    # Sample the local material map in eye coordinates, use luminance variation only.
    with Image.open(IRIS) as im:
        a=np.array(im.convert('L').resize((128,128)),dtype=float)
    v=a[a>20];return np.clip((a-np.median(v))/max(v.std(),1),-1.5,1.5).astype('f')
def trajectory(r,n,profile,sub):
    cfg=profile['geometry'];width=float(cfg['screen_width_mm']);height=float(cfg['screen_height_mm'])
    # Distances are the recorded nose-based estimates, not verified optical centers.
    ox,oy,z=np.array(profile['eye_mm'])+r.normal(0,[2.,2.,6.])
    time=np.arange(n)*.005
    phase=time*2*np.pi/r.uniform(1.95,4.8)*r.choice([-1,1])+r.uniform(0,6.28)
    style=sub%4
    if style==0:
        pts=r.uniform(-1,1,size=(n//120+1,2))*[width*.40,height*.38]
        pos=pts[np.arange(n)//120]
    else:
        pos=np.stack([np.cos(phase),np.sin(phase*(2 if style==1 else 1))],1)*[r.uniform(.16,.41)*width,r.uniform(.22,.434)*height]
    # 30 Hz sample and hold of the stimulus throughout a trial.
    target=pos[np.round(np.floor(time*30)*200/30).astype(int)]
    h=target[:,0]+ox;v=target[:,1]+oy
    target=np.degrees(np.stack([np.arctan2(h,z),np.arctan2(v,np.sqrt(z*z+h*h))],1))
    delay=int(r.integers(12,61))
    drive=target[np.maximum(0,np.arange(n)-delay)].copy()
    off=np.zeros(n,bool)
    if r.random()<.75:
        j=int(r.integers(160,n-175));off[j:j+r.integers(60,165)]=True
        drive[off]=drive[j]+r.choice([-1,1],size=2)*r.uniform(4,11,size=2)
    gaze=drive.copy();alpha=r.uniform(.055,.23)
    for i in range(1,n):
        inc=(drive[i]-gaze[i-1])*alpha
        gaze[i]=gaze[i-1]+np.clip(inc,-1.6,1.6)+r.normal(0,.053,size=2)
    lid=np.zeros(n)
    for j in r.integers(105,n-55,size=r.integers(1,4)):
        lid=np.maximum(lid,np.clip((1.-np.abs(np.arange(n)-j)/r.uniform(12,27))*1.7,0,1))
    return gaze,target,lid,off,delay*5,[ox,oy,z]
def camera(r,p,angle,k):
    c=np.array(p['cam'],float);c[2]*=r.uniform(.88,1.13)
    th=r.uniform(-.20,.20);a,b=np.cos(th),np.sin(th)
    R=np.array([[a,-b,0],[b,a,0],[0,0,1]])@c[3:12].reshape(3,3)
    c[3:12]=R.ravel()
    def point(g):
        h,v=np.radians(g).T
        ray=np.column_stack([np.cos(v)*np.sin(h),-np.sin(v),np.cos(v)*np.cos(h)])
        return ray@R.T
    origin=np.array(p['center'])+r.normal(0,[3.2,3.8])
    c[:2]=origin-c[2]*point(np.array([[3.6,-3.3]]))[0,:2]
    q=point(angle-k)
    return c,c[:2]+q[:,:2]*c[2],origin,q[:,2]
def render(r,xy,origin,scale,lid,tex,iris_mm):
    # Weak perspective in the eye camera. Eyelid motion occludes iris and pupil.
    ppmm=scale/EYEBALL_R_MM
    iris=ppmm*iris_mm*.5*r.uniform(.87,1.1);pup=PUPIL_R_MM*ppmm*r.uniform(.72,1.21)
    ry=r.uniform(.58,.95);aperture=ppmm*r.uniform(3.9,5.7)
    u0=max(0,int(origin[0]-38));u1=min(128,int(origin[0]+39))
    v0=max(0,int(origin[1]-29));v1=min(128,int(origin[1]+30))
    gy,gx=np.mgrid[v0:v1,u0:u1].astype('f')
    tx=(gx-origin[0]).astype('f');ty=(gy-origin[1]).astype('f')
    th=r.uniform(0,6.28);co,si=np.cos(th),np.sin(th)
    texture_strength=r.uniform(.04,.19)
    threshold=r.uniform(.18,.38)*r.normal(1,.12,tx.shape).clip(.55,1.65).astype('f')
    out=[];ref=None
    for j in range(0,len(xy),64):
        p=xy[j:j+64].astype('f')
        u=gx-p[:,0,None,None];v=(gy-p[:,1,None,None])/ry
        rad=np.sqrt(u*u+v*v)
        ii=((co*u+si*v)*36/iris+64).clip(0,127).astype('i4')
        jj=((co*v-si*u)*36/iris+64).clip(0,127).astype('i4')
        col=ALBEDO_IRIS*(1+texture_strength*tex[jj,ii])
        rim=np.clip((iris-rad)*.7+.5,0,1)
        hole=np.clip((pup-rad)*.85+.5,0,1)
        intensity=(ALBEDO_SCLERA*(1-rim)+col*rim)*(1-hole)+hole*ALBEDO_PUPIL
        lidgap=aperture*(1.-lid[j:j+64,None,None].astype('f'))
        opening=np.clip(lidgap*(1.-(tx/scale)**2)-np.abs(ty-.21*(p[:,1,None,None]-origin[1])),0,1)
        brightness=intensity*opening+(1.-opening)*ALBEDO_SKIN
        values=np.log(brightness+.03).astype('f')
        # DVS approximation: accumulated log contrast, at most one spike per 5ms tick.
        if ref is None:ref=values[0].copy()
        for it,frame in enumerate(values):
            delta=frame-ref
            mask=np.abs(delta)>threshold
            yy,xx=np.nonzero(mask)
            if len(xx):
                pol=(delta[yy,xx]>0).astype('i4')
                ref[yy,xx]+=(2*pol-1)*threshold[yy,xx]
                out.append(np.column_stack((np.full(len(xx),j+it),xx+u0,yy+v0,pol)))
    return np.vstack(out).astype('i4')
def events(r,p,signal,bg,n):
    # Sensor efficiency is a randomized nuisance variable matched to training-only event density.
    target=p['freq80']/16*r.uniform(.80,1.16)
    fraction=r.uniform(.16,.51)
    active=np.bincount(signal[:,0],minlength=n)
    rate=np.median(np.convolve(active,np.ones(16)/16,'valid'))
    eff=np.clip(target*fraction/max(rate,1),.003,.95)
    # Approximate contention during strong transitions. Intensity response of the
    # actual camera is unknown. This limit is a randomized simulator setting.
    local=np.convolve(active,np.ones(9)/9,'same')
    cap=r.uniform(7,20)
    accept=np.minimum(eff,cap/np.maximum(1,local[signal[:,0]]))
    signal=signal[r.random(len(signal))<accept]
    flip=r.random()<.3
    if flip:signal[:,3]=1-signal[:,3]
    k=r.poisson(n*target*(1-fraction))
    pixels=r.choice(len(bg),k,p=bg)
    noise=np.column_stack([r.integers(n,size=k),pixels%128,pixels//128,r.binomial(1,.52,k)])
    e=np.vstack((signal,noise)).astype('i4')
    e=e[~np.isin(e[:,2]*128+e[:,1],[79*128+97,57*128+53])]
    e[:,0]=e[:,0]*5000-r.integers(0,5000,size=len(e))
    e=e[e[:,0]>0];e=e[e[:,0].argsort(kind='stable')]
    code=(e[:,0]+4999)//5000*2048+e[:,3]*1024+e[:,2]//4*32+e[:,1]//4
    cum=np.bincount(code,minlength=n*2048).reshape(n,2048).cumsum(0,dtype='i4')
    t=np.arange(64,n)
    hist=np.concatenate((cum[t]-cum[t-16],cum[t]-cum[t-64]),1)
    return hist.clip(0,255).reshape(-1,4,32,32).astype('u1'),e,float(eff),bool(flip)
def build(directory,sequences=96,seed=10429):
    start=time.monotonic();path=Path(directory)
    profile=json.loads((path/'capture_profile.json').read_text())
    bg=np.load(path/'background.npy')**1.16;bg/=bg.sum();tex=texture()
    assert profile['width']==profile['height']==128 and profile['bin_us']==5000
    rng=np.random.default_rng(seed);n=1088;subjects=min(32,sequences)
    kappas=rng.uniform([-4,-2.25],[4,2.25],size=(subjects,2));meta=[];log=[];streams=[]
    for seq in range(sequences):
        r=np.random.default_rng(seed+seq+1)
        group=seq%4
        options=[p for p in profile['records'] if (0 if p['record']==1 else 1 if p['record']<=7 else 2 if p['record']<=23 else 3)==group]
        p=options[int(r.integers(len(options)))]
        uid=(seq+seq//subjects*7)%subjects
        k=kappas[uid]
        for attempt in range(80):
            g,stim,lid,off,delay,eye=trajectory(r,n,p,seq+seq//4)
            c,xy,origin,z=camera(r,p,g,k)
            if z.min()>.11 and xy.min()>3 and xy.max()<125:break
        else:raise ValueError('unsupported viewing geometry')
        signal=render(r,xy,origin,c[2],lid,tex,float(p['iris_mm']))
        x,e,eff,flip=events(r,p,signal,bg,n)
        streams.append(e)
        log.append(dict(sequence=seq,virtual_subject=uid,geometry_record=p['record'],eye_mm=eye,delay_ms=delay,
                        camera=c.tolist(),flip=flip,efficiency=eff,n_events=len(e)))
        logrow=dict(X=x,Y=xy[64:].astype('f'),gaze=g[64:].astype('f'),target=stim[64:].astype('f'),
                    blink=lid[64:]>.42,off=off[64:],uid=np.full(len(x),uid),seq=np.full(len(x),seq),
                    t_us=np.arange(64,n)*5000)
        meta.append(logrow)
        if (seq+1)%8==0 or seq==0:print('synthetic',seq+1,'sec',round(time.monotonic()-start,1),flush=True)
    data={k:np.concatenate([a[k] for a in meta]) for k in meta[0]}
    data.update(cameras=np.array([a['camera'] for a in log]),kappa=kappas,events=np.vstack(streams),
                event_ptr=np.r_[0,np.cumsum([len(e) for e in streams])])
    np.savez_compressed(path/'synthetic.npz',**data)
    counts=data['X'][:,:2].sum((1,2,3))
    info=dict(seed=seed,source='training mounts plus randomized simulated eye motion',subjects=subjects,
        texture=IRIS.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(IRIS.read_bytes()).hexdigest(),
        n=len(counts),events=len(data['events']),median80=float(np.median(counts)),p10_p90=np.percentile(counts,[10,90]).tolist(),sequences=log)
    (path/'simulation.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('generated',info['n'],info['median80'],info['p10_p90'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('directory',type=Path);ap.add_argument('--sequences',type=int,default=96)
    args=ap.parse_args();build(args.directory,args.sequences)
