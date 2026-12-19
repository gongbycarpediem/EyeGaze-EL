"""Sensitivity to observation history, movement labels and CAL/support drift."""
from goal_verify import *
from goal_gate import make
from goal_predict import refine,smooth
from goal_drift import axis
from goal_collect import old_inputs,save
from goal_online import predict
from goal_grid import info


def main():
    a=dict(np.load(G.parent/'from_zero/raw.npz'))
    meta=old_inputs()
    v=(a['split']==1)
    y=target(a['xy'][v])
    s=a['stable'][v]
    mol=a['pursuit'][v]
    valid=lambda x,i=s:stat(x[i],y[i],meta['user'][i])
    ans={}
    for term in ('dual','align','multi','slow','tracking','high','aug','velocity'):
        x=make(term)[0]
        ans[term]=dict(stable=valid(x),moving=valid(x,mol))
        print(term,ans[term]['stable']['macro'],ans[term]['moving']['macro'])
    opts=[make('dual+high+tracking'),make('dual+high+tracking+aug')]
    h=np.concatenate([hypotheses(*p,meta) for p in opts])
    for mode in ('zero_drift','no_history_cal','no_avg'):
        alt=h.copy()
        for i,(q,r,rc) in enumerate(opts):
            clean=smooth(q,meta['user'],meta['eye'],meta['index'],meta['ts']) if mode!='no_avg' else q
            for j,support in enumerate((rc,r)):
                if mode=='no_history_cal':support=r
                k=i*6+j*3
                base=(clean,support,meta['cal_xy'],meta['cal_user'],meta['user'])
                alt[k]=refine(*base)
                for pos,w in enumerate((.5,1.5),1):
                    alt[k+pos]=axis(*base,meta['ts'],meta['cal_ts'],0. if mode=='zero_drift' else w,90.)
        before,end=learn(evidence(alt,meta)[0],meta)
        ans[mode]=dict(before=valid(before),final=valid(end))
        print(mode,ans[mode]['before']['macro'],ans[mode]['final']['macro'])
    # Intentionally separated batch test: given trial boundaries and no repeats.
    q=info(a)
    v,c,_=opts[0]
    r=refine(v,c,meta['cal_xy'],meta['cal_user'],meta['user'])
    med=smooth(r,meta['user'],meta['eye'],meta['index'],meta['ts'])
    ans['whole_session']=stat(predict(q,med,0,True,False),y[s],meta['user'][s])
    print('offline only',ans['whole_session']['macro'])
    save('ablations.json',ans)


if __name__=='__main__':main()
