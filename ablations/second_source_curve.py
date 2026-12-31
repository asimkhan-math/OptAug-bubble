# descriptive, from stored detections: is the Vv gain only in the low-confidence tail?
import pickle,numpy as np
from scipy import stats
S=(42,1,2,3,4,5,6,7)
def pr(tp,n):
    t=np.cumsum(tp); p=t/np.arange(1,len(t)+1); return t/n,p,np.maximum.accumulate(p[::-1])[::-1]
def ap(tp,n):
    r,p,m=pr(tp,n); i=np.searchsorted(r,np.linspace(0,1,101)); return 100*np.mean([m[j] if j<len(m) else 0 for j in i])
def ci(d): d=np.array(d); h=stats.t.ppf(.975,7)*d.std(ddof=1)/8**.5; return '%+.2f [%+.2f, %+.2f]'%(d.mean(),d.mean()-h,d.mean()+h)
A=('HA0','HA1','HK'); D={(a,s):pickle.load(open(f'ablation_runs_final/eval/records/{a}_s{s}.pkl','rb'))['Vv'] for a in A for s in S}
n=8396; q={}
for (a,s),x in D.items():
    r,p,m=pr(x['tp'][0],n); f=2*r*p/np.maximum(r+p,1e-9)
    at=lambda v:100*(m[np.searchsorted(r,v)] if r[-1]>=v else 0)
    cap=min(len(D[k,s]['img']) for k in A)
    q[a,s]=dict(dets=len(r)/141,maxrec=100*r[-1],p20=at(.2),p40=at(.4),p60=at(.6),p80=at(.8),bestF1=100*f.max(),
      AP_eqN=np.mean([ap(t[:cap],n) for t in x['tp']]),AP50_eqN=ap(x['tp'][0][:cap],n),AP_n1=np.mean([ap(t[:n],n) for t in x['tp']]))
for k in q['HK',42]:
    print(k.ljust(9),*['%s %.1f'%(a,np.mean([q[a,s][k] for s in S])) for a in A],' HK-HA1',ci([q['HK',s][k]-q['HA1',s][k] for s in S]),' HK-HA0',ci([q['HK',s][k]-q['HA0',s][k] for s in S]))
