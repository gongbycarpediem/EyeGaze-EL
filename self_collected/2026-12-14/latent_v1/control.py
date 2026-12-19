"""Post-hoc matched filter control on real data, no gating and fixed 4px per axis for both models."""
from common import *
from model import Gaze,predict,track,torch
from aggregate import SEEDS,get
from predict import Online
def main():
    x,r,t,y=capture();cs=cams(r,y)
    results=[];torch.set_num_threads(5)
    known=read(P/'report/selected_by_validation.json')
    for seed in SEEDS:
        net=Gaze(1)
        net.backbone.load_state_dict(torch.load(S/f'ebv_matched/scratch_{seed}/best.pt',weights_only=True,map_location='cpu')['state'])
        loaded=np.loadtxt(P/f'run{seed}/predictions.csv',delimiter=',',skiprows=1)
        for tag,group in [('val',VAL),('late',TEST)]:
            a=loaded[np.isin(loaded[:,0],group)]
            m=np.isin(r,group);ref=a[:,4:6]
            np.testing.assert_array_equal(a[:,:2],np.c_[r[m],t[m]])
            before=predict(net,x[m],cs[m],np.zeros(m.sum(),dtype=int),'cpu')['optical']
            np.testing.assert_allclose(error(before,ref),a[:,19],atol=2e-5)
            out=dict(seed=seed,split=tag)
            for name,estimate in [('old',before),('new_optical',a[:,8:10]),('new_personalized',a[:,10:12])]:
                baseline=track(t[m],r[m],estimate,np.full((len(a),2),4.),np.zeros(len(a)),cs[m])
                out[name+'_fixed_filter_deg']=error(baseline,ref).mean()
            out['complete_deg']=a[:,18].mean()
            results.append(out)
    savecsv(P/'report/filter_control.csv',results)
    for group in ('val','late'):
        part=[q for q in results if q['split']==group]
        print(group,{k:round(np.mean([row[k] for row in part]),5) for k in list(part[0])[2:]})
    # Validate deployment serialization on a real training event segment with no target.
    q=np.flatnonzero(r==30)[55]
    with zipfile.ZipFile(S/'archives/success.zip') as z:
        ev=np.loadtxt(z.open('success/record_030/events.csv'),delimiter=',',skiprows=1,usecols=(1,3,4,5),dtype='i8')
    piece=ev[(ev[:,0]>t[q]-320000)&(ev[:,0]<=t[q])]
    cal=Online(P/known['online_path'],cs[q],1).step(piece,t[q])
    original=Online(P/known['path'],cs[q],1).step(piece,t[q])
    np.testing.assert_allclose(cal['gaze_deg'],original['gaze_deg'])
    assert cal['pupil_ellipse95_semiaxes_px'] and original['pupil_ellipse95_semiaxes_px'] is None
    print('stream export checked')
if __name__=='__main__':main()
