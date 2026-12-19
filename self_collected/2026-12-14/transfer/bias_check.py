"""Exploratory fixed-offset diagnostic. No evaluation targets used in the fit."""
from transfer import HERE,ROOT,ae,Samples,new_model,np,torch,argparse
from predict import write,yaw_pitch

def main(seed):
    out=HERE/f'results_{seed}'
    data=Samples('cuda',32)
    src=np.flatnonzero((data.ids>=28)&(data.ids<=31))
    test=data.late
    assert len(src)==2954 and data.ids[src].max()<data.ids[test].min()
    d=np.genfromtxt(out/'predictions.csv',delimiter=',',names=True)
    d=d[d['record']>=32]
    np.testing.assert_array_equal(d['t_us'],data.ticks[test])
    _,_,y,old,records=ae.load_records()
    idx,_,screen,_=ae.pair(records,(32,40))
    np.testing.assert_array_equal(test,idx)
    ref=data.map(y[test],'late')
    rows=[]
    table=np.c_[data.ids[test],data.ticks[test]]
    header=['record','t_us']
    for label,name in [('before','before'),('ebv','finetuned'),('scratch','scratch'),('previous_cnn','previous_cnn')]:
        if name=='previous_cnn':
            cal_pred=old['masked_adapt'][src]
        else:
            m=new_model(seed,'ebv' if label=='before' else 'scratch')
            if label!='before':
                ck=torch.load(HERE/f'{label}_{seed}/best.pt',weights_only=True,map_location='cpu')
                m.load_state_dict(ck['state'],strict=True)
            cal_pred=data.predict(m.cuda(),src)
        correction=(y[src].astype(float)-cal_pred).mean(0)
        xy=np.c_[d[name+'_x'],d[name+'_y']]
        shifted=xy+correction
        ray=data.map(shifted,'late')
        err=ae.angles(ray,ref)
        row=dict(model=name,cal_n=len(src),n=len(test),add_x=correction[0],add_y=correction[1],
                 original_deg=d[name+'_pupil_deg'].mean(),corrected_deg=err.mean(),screen_deg=ae.angles(ray,screen).mean(),
                 uncorrected_dx=(xy-y[test]).mean(0)[0],uncorrected_dy=(xy-y[test]).mean(0)[1],
                 px=np.linalg.norm(shifted-y[test],axis=1).mean())
        print(row,flush=True);rows.append(row)
        table=np.c_[table,shifted,yaw_pitch(ray),err]
        header.extend([name+'_'+k for k in ('x','y','yaw','pitch','pupil_deg')])
    write(out/'offsets.csv',rows)
    np.savetxt(out/'corrected.csv',table,delimiter=',',fmt=['%d','%d']+['%.7f']*(len(header)-2),header=','.join(header),comments='')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',default=3407,type=int);main(p.parse_args().seed)
