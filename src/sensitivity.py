"""Why is LIME fidelity low? Re-runs LIME on the first 30 rows under other settings: python src/sensitivity.py"""
import numpy as np, pandas as pd, explain as E
from lime.lime_tabular import LimeTabularExplainer
X=pd.read_csv('artifacts/X_test.csv'); tr=pd.read_csv('artifacts/X_train.csv')
ev=pd.read_csv('experiments/explanation_eval.csv')
ex=E.build_lime_explainer()
names=E.feature_names(); pay=[n for n in names if n.startswith('PAY_') and 'AMT' not in n]
records=[]
def run(cat, kw=None, disc=True, rows=ev.test_row[:30]):
    e=LimeTabularExplainer(tr.to_numpy(float),feature_names=names,categorical_features=[names.index(c) for c in cat],mode='classification',discretize_continuous=disc,kernel_width=kw,random_state=42)
    r=[];g=[];ag=[]
    for i in rows:
        row=X.iloc[[i]]
        x=e.explain_instance(row.to_numpy(float)[0],E.predict_proba,labels=(1,),num_features=23,num_samples=5000)
        w=dict(x.local_exp[1]); l={'contributions':[w[k] for k in range(23)],'feature_names':names}
        r.append(x.score); g.append(abs(x.local_pred[0]-E.load_model().predict_proba(row)[0,1]))
        ag.append(len(set(E.top_features(l))&set(E.top_features(E.explain_shap(row))))/3)
    records.append({'categorical_count':len(cat),'kernel_width':kw or 'default','discretize':disc,'median_r2':np.median(r),'median_abs_gap':np.median(g),'mean_top3_agreement':np.mean(ag)})
    print(f'cat={len(cat)} kw={kw} disc={disc}: R2 med {np.median(r):.3f} gap med {np.median(g):.3f} agree mean {np.mean(ag):.3f}')
cat=E.CATEGORICAL
run(cat); run(cat+pay); run(cat,kw=1.0); run(cat,kw=2.0); run(cat,disc=False)
pd.DataFrame(records).to_csv('experiments/lime_sensitivity.csv',index=False)
