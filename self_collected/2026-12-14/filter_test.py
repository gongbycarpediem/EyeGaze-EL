from pathlib import Path
s=Path('prepare.py').read_text(encoding='utf-8-sig')
s=s.replace(' code=(f',""" keep=~np.isin(pix,[79*128+97,57*128+53])
 t,x,y,f=[v[keep] for v in [t,x,y,f]]
 code=(f""").replace('inputs.npz','filtered.npz').replace('records.csv','filtered_records.csv')
exec(compile(s,'prepare_filtered','exec'))
s=Path('train.py').read_text(encoding='utf-8-sig').replace('inputs.npz','filtered.npz').replace("['original','adapt']","['masked','masked_adapt']").replace("mode=='adapt'","mode=='masked_adapt'").replace('metrics.csv','filtered_metrics.csv')
exec(compile(s,'train_filtered','exec'))
