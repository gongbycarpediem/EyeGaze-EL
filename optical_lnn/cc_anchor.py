"""Episodic angular regression with differentiable support-only calibration."""
from cc_affine import *
from zero_data import F


class AnchorPool(DualPool):
    def args(self,ids,fx):
        # Uniform left-right flip within the query and support batch.
        flags=fx[:1].expand(len(ids)+len(self.support),2)
        args=super().args(torch.cat([ids,self.support]),flags)
        return (*args,self.refs[ids],self.gold,self.interp[ids])


def build_anchors(p):
    a=p.a
    geo=p.geom.cpu().numpy()
    # Only explicitly marked per-eye CAL frames are eligible.
    all_ids=[]
    refs=np.zeros((len(geo),9),np.int64)
    coeff=np.zeros((len(geo),9),'f4')
    gold=[]
    l=p.link.cpu().numpy()
    base=unit(geo[:,:3]+geo[l,:3])
    for u in np.unique(a['user']):
        cal=np.where((a['user']==u)&a['cal'])[0]
        ids=np.where(a['user']==u)[0]
        pts=np.unique(a['xy'][cal],axis=0)
        n=len(pts)
        reps=[]
        for xy in pts:
            these=cal[np.all(a['xy'][cal]==xy,axis=1)]
            assert len(these)
            # Find two representative paired images at each labelled point.
            paired=[]
            for j in (0,1):
                v=these[a['eye'][these]==j]
                if not len(v):v=these
                b=v[len(v)//3:]
                f=np.c_[geo[b,:3],geo[l[b],:3],geo[b,12:13],geo[l[b],12:13]]
                paired.append(b[np.square(f-np.median(f,axis=0)).sum(1).argmin()])
            reps.append(paired)
        loc=unit(base[reps].mean(1))
        y=screen(pts)
        refs[ids,:n]=np.arange(len(gold),len(gold)+n)
        refs[ids,n:]=len(gold)
        gold.extend(y);all_ids.extend(np.array(reps).flatten().tolist())
        kernel=lambda x:np.exp((x@loc.T-1.)/.63**2)
        # Downweight outlying calibrations using geometric discrepancy.
        w=.24*(1+(np.linalg.norm(y-loc,axis=1)/.16)**4)
        coeff[ids,:n]=kernel(base[ids])@np.linalg.inv(kernel(loc)+np.diag(w))
    all_ids=np.array(all_ids)
    assert np.all(a['cal'][all_ids])
    p.support,p.refs,p.gold,p.interp=map(cuda,(all_ids,refs,np.array(gold,'f4'),coeff))
    return p


class Anchored(Binocular):
    def forward(self,patch,geo,dt,active,fx,refs,gold,w):
        raw=super().forward(patch,geo,dt,active,fx)
        b=len(refs)
        anchor=F.normalize(raw[b:].reshape(-1,2,3).mean(1),dim=-1)
        delta=gold-anchor
        delta=delta/(1.+(delta.square().sum(1,keepdim=True)/.22**2)**2)
        return F.normalize(raw[:b]+(w[:,:,None]*delta[refs]).sum(1),dim=-1)


if __name__=='__main__':
    torch.set_num_threads(2)
    a=train_data()
    p=build_anchors(pool(a,cached(a,'train'),cls=AnchorPool))
    models=[fit(p,'support',i,typ=Anchored,epochs=64) for i in [7201,7202,7203]]
    a=val_data()
    validate(models,build_anchors(pool(a,cached(a,'val'),cls=AnchorPool)))
