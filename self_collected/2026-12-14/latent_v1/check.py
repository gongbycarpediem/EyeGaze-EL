"""Integrity, causality and failure-mode tests. No assessment score is used here."""
import sys,tempfile,unittest
from common import *
sys.path.insert(0,str(P/'capture_ready'))
from hook import Recorder,protocol
from validate import check
from latent import fit,DELAY,posterior
from model import Gaze,track,predict,torch
from predict import Online
from calibrate import estimate_offset,personalize
torch.set_num_threads(3)
class Tests(unittest.TestCase):
    def test_profile_and_synthetic_integrity(self):
        p=read(DATA/'capture_profile.json');m=read(DATA/'simulation.json')
        self.assertEqual(set(t['record'] for t in p['records']),set(TRAIN))
        self.assertTrue(set(q['geometry_record'] for q in m['sequences'])<=set(TRAIN))
        self.assertEqual(sha(GEN/m['texture']),m['sha256'])
        d=np.load(DATA/'synthetic.npz');cam=d['cameras'][d['seq']]
        self.assertEqual(len(d['Y']),98304)
        np.testing.assert_allclose(optical(d['Y'],cam)+d['kappa'][d['uid']],d['gaze'],atol=.002)
        ev=d['events'];ptr=d['event_ptr'];x=d['X']
        self.assertEqual(int(ptr[-1]),len(ev))
        self.assertTrue(np.all((ev[:,1:3]>=0)&(ev[:,1:3]<128)) and np.isin(ev[:,3],[0,1]).all())
        for i in range(len(ptr)-1):
            part=ev[ptr[i]:ptr[i+1]]
            self.assertTrue((np.diff(part[:,0])>=0).all())
            for k in (0,511,1023):
                ix=i*1024+k;end=d['t_us'][ix]
                for j,width in enumerate((80000,320000)):
                    _,u,v,f=part[(part[:,0]<=end)&(part[:,0]>end-width)].T
                    h=np.bincount(1024*f+(v//4)*32+u//4,minlength=2048).reshape(2,32,32)
                    np.testing.assert_array_equal(x[ix,2*j:2*j+2],h.clip(0,255))
    def test_clock_offset_fixture(self):
        # Irregular drive with known delay and angular offset. Unit test only.
        n=800;tt=np.arange(n)/100
        def f(t):return np.stack((8*np.sin(t*3)+3*np.cos(t*5),6*np.cos(t*2.5)),axis=-1)
        target=f(tt[None]-DELAY[:,None]/1000)
        z=f(tt-.15)-[1.,-.7]
        o=dict(record=1,idx=np.arange(n),dt=np.full(n,.01),subject=1,targets=target,good=np.ones((len(DELAY),n),bool),
               sigma=np.ones(n),artifact=np.full(n,-6),blink=np.full(n,-6),z=z,G=z.copy())
        import contextlib,io
        with contextlib.redirect_stdout(io.StringIO()):k,hist=fit([o],iterations=6)
        self.assertLessEqual(abs(DELAY[o['lag']]-150),15)
        np.testing.assert_allclose(k[1],[1.,-.7],atol=.22)
        self.assertGreater(o['prob'][:,0].mean(),.9)
    def test_hidden_states(self):
        a=np.load(DATA/'posterior.npz');prob=a['post']
        self.assertEqual(set(a['record']),set(TRAIN))
        np.testing.assert_allclose(prob.sum(1),1)
        self.assertTrue((a['weight'][prob[:,1:].max(1)>.5]==0).all())
        for j in [1,2,3]:self.assertGreater((prob[:,j]>.5).sum(),0)
        isolated=posterior(np.eye(4).repeat(20,axis=0)*10,np.full(80,.01))
        np.testing.assert_array_equal(isolated[10::20].argmax(1),np.arange(4))
    def test_rejected_gradient(self):
        net=Gaze(2)
        x=torch.rand(2,4,32,32,requires_grad=True)
        cam=torch.as_tensor(np.tile(np.array(read(DATA/'capture_profile.json')['records'][0]['cam']),(2,1)),dtype=torch.float32)
        out=net(x,cam,torch.tensor([1,2]))
        loss=net.objective(out,torch.tensor([[60.,60.],[96.,96.]]),torch.zeros(2,2),
              torch.tensor([1.,0.]),torch.tensor([0.,1.]),torch.zeros(2),torch.ones(2,2))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(x.grad[0].abs().sum()>0)
        self.assertEqual(float(x.grad[1].abs().sum()),0.)
        self.assertEqual(float(net.kappa.weight.grad[2].abs().sum()),0.)
        self.assertTrue(out['sd'].min()>.64)
    def test_real_online(self):
        # Replay a training trace through the raw event API and compare against batch features.
        x,r,t,y=capture();c=cams(r,y)
        i=28;ix=np.flatnonzero(r==i)[100:124]
        with zipfile.ZipFile(S/'archives/success.zip') as z:
            stream=np.loadtxt(z.open(f'success/record_{i:03d}/events.csv'),delimiter=',',skiprows=1,usecols=(1,3,4,5),dtype='i8')
        run=Online(P/'run42/best.pt',c[ix[0]],1)
        out=predict(run.net,x[ix],c[ix],np.full(len(ix),run.uid),'cpu')
        g=track(t[ix],r[ix],out['gaze'],out['sd'],out['blink'],c[ix])
        last=t[ix[0]]-320000
        for j,h in enumerate(ix):
            row=run.step(stream[(stream[:,0]>last)&(stream[:,0]<=t[h])],t[h])
            np.testing.assert_allclose(row['gaze_deg'],g[j],atol=.003)
            np.testing.assert_allclose(row['pupil_xy'],out['center'][j],atol=.0005)
            last=t[h]
        with self.assertRaises(ValueError):run.step(np.array([[last+100,2,5,0]]),last+10)
        with self.assertRaises(ValueError):run.step(np.empty((0,4)),last)
        run.reset();self.assertIsNone(run.t)
    def test_personalization(self):
        pts=np.array([[i,j] for i in (-8,0,8) for j in (-6,0,6)],float)
        k=estimate_offset(pts-[2,-1],pts,np.arange(9))
        np.testing.assert_allclose(k,[2,-1],atol=.12)
        with tempfile.TemporaryDirectory() as tmp:
            temp=Path(tmp)/'new.pt';src=P/'run42/best.pt';before=sha(src)
            personalize(src,temp,2,k)
            obj=torch.load(temp,map_location='cpu',weights_only=True)
            self.assertEqual(before,sha(src))
            np.testing.assert_allclose(6*torch.tanh(obj['state']['kappa.weight'][obj['subjects'][2]]/6),k,atol=1e-5)
            self.assertEqual(float(obj['state']['kappa.weight'][0].abs().sum()),0.)
            with self.assertRaises(FileExistsError):personalize(src,temp,1,k)
    def test_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta=read(P/'capture_ready/metadata.example.json')
            with Recorder(tmp,meta) as log:
                for i,(kind,j,frame,x,y) in enumerate(protocol()):
                    time=1000000+round(i*1e9/30)
                    log.log('presentation',sequence=i,frame_id=i,stimulus_id=str(j),kind=kind,planned_ns=time,submit_ns=time,
                            present_ns=None,x_mm=x,y_mm=y,visible=1)
                for i,t in enumerate([0,45000000,90000000]):
                    log.log('sync',pulse_id=i,device_us=t,host_ns=t*1000+100,source='fixture')
                log.log('pupil',observation_id=1,frame_id=1,device_us=34500,start_us=30000,end_us=40000,raw_x=75,raw_y=77,
                        corrected_x=None,corrected_y=None,method='manual',valid=1,blink=0,annotator='A')
            q=check(log.root)
            self.assertIn('physical_display_onset_incomplete',q['warnings'])
            self.assertIn('unverified_sync_source',q['warnings'])
            self.assertAlmostEqual(q['mapping']['intercept_ns'],100)
            with self.assertRaises(FileExistsError):Recorder(tmp,meta)
if __name__=='__main__':unittest.main(verbosity=2)
