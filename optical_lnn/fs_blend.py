"""Optional label-blind pixel averaging of two predictors, no rounding."""
from fs_source import np,RUN

def main():
    for model,name in [('Fusion','Blend'),('Gated','GatedBlend'),('Temporal','Final')]:
        a=dict(np.load(RUN/'LNN.npz'))
        b=dict(np.load(RUN/f'{model}.npz'))
        for k in a:
            if k!='pred_xy':np.testing.assert_array_equal(a[k],b[k])
        a['pred_xy']=(a['pred_xy']+b['pred_xy'])/2
        path=RUN/f'{name}.npz'
        if path.is_file():
            np.testing.assert_array_equal(a['pred_xy'],np.load(path)['pred_xy'])
        else:np.savez_compressed(path,**a)

if __name__=='__main__':main()
