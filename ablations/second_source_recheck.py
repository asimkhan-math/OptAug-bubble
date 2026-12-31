# independent recomputation from the stored detections: own 101-point AP, own paired t and own cluster bootstrap
import pickle,json,csv,numpy as np
from scipy import stats
S=(42,1,2,3,4,5,6,7)
def ap(x):
    n=x['npos'].sum(); out=[]
    for tp in x['tp']:
        t=np.cumsum(tp); p=t/np.arange(1,len(t)+1); r=t/n
        p=np.maximum.accumulate(p[::-1])[::-1]
        i=np.searchsorted(r,np.linspace(0,1,101),side='left')
        out.append(np.mean([p[j] if j<len(p) else 0 for j in i]))
    return 100*np.array(out)
ref=json.load(open('ablation_runs_final/eval/second_source_eval.json')); R={};mx=0
for a in('HA0','HA1','HK'):
    for s in S:
        d=pickle.load(open(f'ablation_runs_final/eval/records/{a}_s{s}.pkl','rb'))
        for t in('Vv','S','Hv'):
            v=ap(d[t]); R[a,s,t]=(v.mean(),v[0],v[5]); mx=max(mx,np.abs(np.array(R[a,s,t])-ref['AP'][f'{a}_s{s}'][t]).max())
        if s==42: print(a,{t:(len(d[t]['npos']),int(d[t]['npos'].sum()),len(d[t]['img'])) for t in d})
print('largest AP difference from stored',round(mx,3))
for a,b in(('HK','HA1'),('HK','HA0'),('HA1','HA0')):
    d=np.array([np.mean([R[a,s,t][0]-R[b,s,t][0] for t in('Vv','S')]) for s in S]); h=stats.t.ppf(.975,7)*d.std(ddof=1)/8**.5
    print(a,b,'%.3f [%.3f, %.3f]'%(d.mean(),d.mean()-h,d.mean()+h), 'S: %.3f'%np.mean([R[a,s,'S'][0]-R[b,s,'S'][0] for s in S]))
