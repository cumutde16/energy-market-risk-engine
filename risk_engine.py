"""Synthetic electricity-price early warning prototype; not trading advice."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, average_precision_score

FEATURES = ['price', 'demand', 'supply', 'reserve', 'rolling_mean', 'rolling_std', 'price_change', 'hour_sin', 'hour_cos']

def generate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    demand = 65 + 12*np.sin(2*np.pi*(t-8)/24) + rng.normal(0,4,n)
    supply = 86 + rng.normal(0,5,n)
    stress = np.zeros(n)
    for i in range(1,n):
        stress[i] = max(0, .86*stress[i-1] + rng.normal(0,1.3) + (rng.uniform(8,20) if rng.random()<.025 else 0))
    supply -= stress
    reserve = supply-demand
    price = 35 + .7*demand + 2.8*np.maximum(0, 12-reserve) + rng.normal(0,5,n)
    return pd.DataFrame({'price':price,'demand':demand,'supply':supply},index=pd.date_range('2025-01-01',periods=n,freq='h',tz='UTC'))

def prepare(df, spike=115):
    x=df.copy()
    x['reserve']=x.supply-x.demand
    x['rolling_mean']=x.price.rolling(24).mean()
    x['rolling_std']=x.price.rolling(24).std()
    x['price_change']=x.price.diff()
    x['hour_sin']=np.sin(2*np.pi*x.index.hour/24)
    x['hour_cos']=np.cos(2*np.pi*x.index.hour/24)
    future=x.price.shift(-1)
    x['target']=(future>=spike).where(future.notna())
    return x.dropna(subset=FEATURES+['target'])

def metrics(y,p,threshold):
    pred=p>=threshold
    y=np.asarray(y,dtype=int)
    return {'precision':float(precision_score(y,pred,zero_division=0)), 'recall':float(recall_score(y,pred,zero_division=0)), 'average_precision':float(average_precision_score(y,p)), 'false_alarms':int(np.sum(pred & (y==0))), 'missed_events':int(np.sum(~pred & (y==1))), 'alerts':int(pred.sum()),'events':int(y.sum()),'samples':len(y)}

def choose_threshold(y,p,min_recall=.9):
    options=[(float(t),metrics(y,p,t)) for t in np.linspace(0,1,101)]
    feasible=[(t,m) for t,m in options if m['recall']>=min_recall]
    return max(feasible,key=lambda z:(z[1]['precision'],z[0]))[0] if feasible else max(options,key=lambda z:z[1]['recall'])[0]

def backtest(data):
    # Expanding training window; disjoint validation/test blocks, one-row gap for next-hour labels.
    n=len(data); block=n//10; folds=[]
    for start in range(5*block, n-block+1,block):
        train=data.iloc[:start-block-1]; val=data.iloc[start-block:start-1]; test=data.iloc[start:start+block]
        if min(train.target.nunique(),val.target.nunique(),test.target.nunique())<2: continue
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        model.fit(train[FEATURES],train.target.astype(int))
        vp=model.predict_proba(val[FEATURES])[:,1]; threshold=choose_threshold(val.target,vp)
        p=model.predict_proba(test[FEATURES])[:,1]
        # Persistence baseline: rank by current price; threshold is fixed spike definition.
        baseline=(test.price>=115).astype(float).to_numpy()
        folds.append({'test_start':str(test.index[0]),'test_end':str(test.index[-1]),'threshold':threshold,'model':metrics(test.target,p,threshold),'persistence':metrics(test.target,baseline,.5)})
    return folds

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',default='report.json'); args=parser.parse_args()
    data=prepare(generate()); folds=backtest(data)
    report={'data':'synthetic, seed 42','target':'next-hour price >= 115 synthetic price units','folds':folds,'mean_model_precision':float(np.mean([f['model']['precision'] for f in folds])),'mean_model_recall':float(np.mean([f['model']['recall'] for f in folds]))}
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
