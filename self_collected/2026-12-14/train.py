import torch,numpy as np,os,csv
from pathlib import Path
from torch import nn
os.chdir(Path(__file__).parent)
torch.set_num_threads(3)
d=np.load('inputs.npz');ids=d['I'];device='cuda'
X=torch.tensor(d['X'],device=device);Y=torch.tensor(d['Y'],device=device)
grid=torch.cartesian_prod(torch.arange(32),torch.arange(32)).flip(1).float().to(device)*4+1.5
results=[]
for mode in ['original','adapt']:
 torch.manual_seed(42)
 train=(ids<=23) | ((mode=='adapt')&(ids>=28)&(ids<=31))
 valid=(ids>=24)&(ids<=27)
 idx=torch.tensor(np.where(train)[0],device=device)
 model=nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,24,5,padding=2),nn.SiLU(),nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,1,1),nn.Flatten()).to(device,memory_format=torch.channels_last)
 opt=torch.optim.AdamW(model.parameters(),lr=.003)
 def forward(j):return model(X[j].float().log1p().contiguous(memory_format=torch.channels_last))
 @torch.no_grad()
 def predict(mask):
  out=[]
  for j in torch.tensor(np.where(mask)[0],device=device).split(256):
   s=forward(j);peak=grid[s.argmax(1)]
   local=((grid[None]-peak[:,None])**2).sum(-1)<=144
   out.append(s.masked_fill(~local,-1e6).softmax(-1)@grid)
  return torch.cat(out)
 best=1e9
 for epoch in range(12):
  if epoch==9:opt.param_groups[0]['lr']=.0008
  for j in idx[torch.randperm(len(idx),device=device)].split(256):
   s=forward(j);target=(-((grid[None]-Y[j,None])**2).sum(-1)/18).softmax(1)
   loss=-(target*s.log_softmax(1)).sum(1).mean()
   opt.zero_grad();loss.backward();opt.step()
  err=(predict(valid)-Y[valid]).norm(dim=1).mean().item()
  print(mode,epoch+1,err,flush=True)
  if err<best:
   best=err;torch.save(dict(epoch=epoch+1,state=model.state_dict()),mode+'.pt')
 ck=torch.load(mode+'.pt',weights_only=True);model.load_state_dict(ck['state'])
 pred=predict(ids>0).cpu().numpy();truth=d['Y']
 np.savetxt(mode+'_prediction.csv',np.c_[ids,d['T'],truth,pred],fmt='%d,%d,%.2f,%.2f,%.3f,%.3f',header='record,t_us,x,y,pred_x,pred_y',comments='')
 for name,mask in [('train',train),('val',valid),('late',(ids>=32)),('all_new',ids>=28)]:
  if mode=='adapt' and name=='all_new':continue
  for modelname,P in [('constant',truth[train].mean(0)),('net',pred)]:
   e=np.linalg.norm(truth-P,axis=1)[mask]
   results.append([mode,ck['epoch'],name,modelname,len(e),e.mean(),np.median(e),np.percentile(e,90),(e<=3).mean(),(e>10).mean()])
 with open('metrics.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('mode,epoch,split,model,n,mean,median,p90,le3,gt10'.split(','));w.writerows(results)
