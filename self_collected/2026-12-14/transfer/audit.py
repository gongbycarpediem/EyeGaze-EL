"""Independent angle check and paired errors. No changes to the trained models."""
from transfer import np,ae,HERE,ROOT,torch,argparse,base_file,filehash,json
from predict import write
import csv

def rays(d,name):
    a=np.radians(d[name+'_yaw'])
    b=np.radians(d[name+'_pitch'])
    return np.c_[np.cos(b)*np.sin(a),-np.sin(b),np.cos(b)*np.cos(a)]

def degrees(a,b):
    return np.rad2deg(2*np.arcsin(np.clip(np.linalg.norm(a-b,axis=1)*.5,0,1)))

def run(seed):
    out=HERE/f'results_{seed}'
    rows=np.genfromtxt(out/'predictions.csv',names=True,delimiter=',')
    truth=np.load(ROOT/'inputs.npz')
    r=rows['record']
    pick=((truth['I']>=24)&(truth['I']<=27))|(truth['I']>=32)
    np.testing.assert_array_equal(r,truth['I'][pick])
    np.testing.assert_array_equal(rows['t_us'],truth['T'][pick])
    np.testing.assert_allclose(np.c_[rows['manual_x'],rows['manual_y']],truth['Y'][pick],atol=1e-6)
    assert len(rows)==12326 and len(set(zip(r,rows['t_us'])))==len(rows)
    modes=['before','finetuned','scratch','previous_cnn','fixed']
    for mode in modes:
        for field,target in [('pupil','manual'),('screen','screen')]:
            err=degrees(rays(rows,mode),rays(rows,target))
            np.testing.assert_allclose(err,rows[mode+'_'+field+'_deg'],atol=5e-7,rtol=0)
    with open(out/'scores.csv',encoding='utf-8-sig') as f:
        table=list(csv.DictReader(f))
    for x in table:
        sel=(r>=32) if x['split']=='late' else (r<32)
        for k,key in [('pupil_deg','mean_deg'),('screen_deg','screen_mean_deg'),('px','px')]:
            assert abs(float(x[key])-rows[x['model']+'_'+k][sel].mean())<1e-6
    print('Verified keys and angles for',len(rows),'timestamps and',len(modes),'models')
    p=base_file(seed)
    ck=torch.load(p,map_location='cpu',weights_only=True)['model']
    ft=torch.load(HERE/f'ebv_{seed}/best.pt',map_location='cpu',weights_only=True)['state']
    assert list(ck)==list(ft)
    diff=[k for k in ck if not torch.equal(ck[k],ft[k])]
    assert any('blocks.0.' in k for k in diff) and any('blocks.1.' in k for k in diff) and 'base.out.pixel.weight' in diff
    print('Changed',len(diff),'tensors including both SSM blocks and pixel head. Source SHA256',filehash(p))
    raw=ae.load_records()
    checks=[]
    for split,(cal,ev) in ae.SPLITS.items():
        sub=rows[r>=32] if split=='late' else rows[r<32]
        m=np.c_[sub['manual_x'],sub['manual_y']]
        variants=[(cal,lag) for lag in (0,100,200,300)]+[((cal[0],cal[0]+1),0),((cal[1]-1,cal[1]),0)]
        for bounds,lag in variants:
            row=dict(split=split,cal=f'{bounds[0]}-{bounds[1]}',lag_ms=lag)
            try:
                model,info=ae.fit(raw[-1],raw[2],bounds,lag)
            except ValueError as ex:
                checks.append(dict(row,status=str(ex)))
                continue
            ref=ae.rays_for(m,model)
            row['status']='available'
            for name in modes:
                pxy=np.c_[sub[name+'_x'],sub[name+'_y']]
                ang=ae.angles(ae.rays_for(pxy,model),ref)
                row[name]=ang.mean()
                if lag==0 and bounds==cal:
                    np.testing.assert_allclose(ang,sub[name+'_pupil_deg'],atol=.0004,rtol=0)
            row['gain_vs_scratch']=row['scratch']-row['finetuned']
            checks.append(row)
    write(out/'sensitivity.csv',checks)
    late=rows[r>=32]
    for mode in modes:
        xy=np.c_[late[mode+'_x'],late[mode+'_y']]
        y=np.c_[late['manual_x'],late['manual_y']]
        dim=np.std(xy,0)
        cor=[np.corrcoef(xy[:,i],y[:,i])[0,1] if dim[i]>1e-5 else np.nan for i in [0,1]]
        print(mode,'mean predicted',xy.mean(0).round(3),'std',dim.round(3),'corr',np.round(cor,3))
    paired=[]
    for name in ['before','scratch','previous_cnn','fixed']:
        for key in ['pupil_deg','screen_deg','px']:
            baseline=late[name+'_'+key]
            delta=baseline-late['finetuned_'+key]
            rec=np.array([delta[late['record']==j].mean() for j in range(32,41)])
            paired.append(dict(comparator=name,metric=key,mean_reduction=delta.mean(),
                        percent_reduction=100*delta.mean()/baseline.mean(),records_improved=int((rec>0).sum()),
                        record_min_reduction=rec.min(),record_max_reduction=rec.max()))
    write(out/'paired.csv',paired)
    print('All checks passed.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',default=3407,type=int)
    run(ap.parse_args().seed)
