# CKD SINGLE-CELL KAGGLE EXPERIMENT | Original XGBoost-ADASYN vs stronger models
# Set Kaggle Settings > Accelerator > GPU, then paste THIS ENTIRE SCRIPT into ONE cell.
# Standalone experiment: no previous notebook cells or uploaded dataset required.
# IMPORTANT: A NEW synthetic data generator is used; this does not reproduce the
# manuscript's missing dataset or validate any model for clinical diagnosis.

import sys, subprocess, importlib.util, json, time, warnings, zipfile, os
from pathlib import Path
for module, package in [('imblearn','imbalanced-learn'), ('xgboost','xgboost'),
                        ('lightgbm','lightgbm'), ('catboost','catboost'),
                        ('joblib','joblib')]:
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib, xgboost as xgb
from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
                             recall_score, confusion_matrix, roc_curve, classification_report)
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# The CKD_FAST_TEST environment flag is only for short local functionality tests.
FAST = os.environ.get('CKD_FAST_TEST','0') == '1'
SEED, N, N_EXTERNAL = 20261127, (5000 if FAST else 100000), (1500 if FAST else 20000)
ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('/mnt/data')
OUT = ROOT/'CKD_Independent_Benchmark'
OUT.mkdir(parents=True, exist_ok=True)
RAW = ['Age','Gender','Serum_Creatinine','BUN','eGFR','Systolic_BP',
       'Diastolic_BP','Hemoglobin','Albumin','Diabetes','Hypertension']
ENG = ['Creatinine_BUN_Ratio','BP_Product']
START = time.time()

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))

def generate(n, seed, noise=1.0):
    """Transparent illustrative population simulation; CKD latent status is drawn
    BEFORE biomarker measurements. Not medically validated or a real diagnosis."""
    r = np.random.default_rng(seed)
    age = np.clip(np.rint(r.normal(54, 16, n)),18,90).astype(int)
    male = r.binomial(1, .49, n)
    diab = r.binomial(1, sigmoid(-1.15 + .027*(age-50)), n)
    htn = r.binomial(1, sigmoid(-.4 + .033*(age-50) + .55*diab), n)
    latent = r.normal(0, 1, n)
    p = sigmoid(-.65 + .018*(age-50) + .8*diab + .55*htn + .34*latent)
    ckd = r.binomial(1, p, n).astype(int)  # assigned independently of measured biomarkers
    egfr = np.clip(99 - (24+5*diab)*ckd - .22*(age-50) - 4*diab
                   + r.normal(0,16*noise,n), 8, 150)
    cr = np.clip(.85 + .50*ckd + .16*ckd*diab + .008*(age-50)
                 + .10*male + r.normal(0,.27*noise,n), .3,6)
    bun = np.clip(14 + 12*ckd + 2.4*diab + r.normal(0,9*noise,n), 3,95)
    sbp = np.clip(118 + .35*(age-50) + 15*htn + 4*ckd*htn
                  + r.normal(0,14*noise,n),80,220)
    dbp = np.clip(77 + .12*(age-50) + 9*htn + r.normal(0,9*noise,n),45,135)
    hb = np.clip(14.2 + .65*male - 1.1*ckd - .3*diab
                 + r.normal(0,1.25*noise,n),6,20)
    albumin = np.clip(4.15 - .32*ckd - .1*diab
                      + r.normal(0,.40*noise,n),1.5,5.8)
    return pd.DataFrame({'Age':age, 'Gender':np.where(male==1,'M','F'), 'Serum_Creatinine':cr,
          'BUN':bun, 'eGFR':egfr, 'Systolic_BP':sbp, 'Diastolic_BP':dbp,
          'Hemoglobin':hb, 'Albumin':albumin, 'Diabetes':diab,
          'Hypertension':htn, 'CKD':ckd})

def feat(data):
    x = data[RAW].copy()
    if x['Gender'].dtype == 'object':
        x['Gender'] = x['Gender'].map({'F':0, 'M':1})
    x = x.astype('float32')
    x['Creatinine_BUN_Ratio'] = x['Serum_Creatinine']/x['BUN'].clip(lower=1e-5)
    x['BP_Product'] = x['Systolic_BP']*x['Diastolic_BP']/1000
    return x

def xgb_pipe(params, adasyn=False, raw_only=False):
    cfg = dict(objective='binary:logistic', eval_metric='logloss',
               tree_method='hist', device=DEVICE, random_state=SEED, n_jobs=2)
    cfg.update(params)
    steps = [('scale',StandardScaler())]
    if adasyn: steps.append(('adasyn',ADASYN(random_state=SEED,n_neighbors=5)))
    steps.append(('model',xgb.XGBClassifier(**cfg)))
    return ImbPipeline(steps)

def metrics(y, p, threshold=.5):
    pred = (np.asarray(p) >= threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y,pred)),
            'roc_auc':float(roc_auc_score(y,p)),
            'f1_ckd':float(f1_score(y,pred,zero_division=0)),
            'precision_ckd':float(precision_score(y,pred,zero_division=0)),
            'sensitivity':float(recall_score(y,pred,zero_division=0)),
            'specificity':float(tn/(tn+fp)),
            'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}

def acc_threshold(y,p):
    candidates = np.round(np.linspace(.20,.80,121),4)
    vals = np.array([accuracy_score(y,p>=t) for t in candidates])
    # Resolve ties by choosing the threshold closest to the conventional 0.5.
    ids = np.flatnonzero(vals >= vals.max()-1e-12)
    best = ids[np.argmin(np.abs(candidates[ids]-.5))]
    return float(candidates[best])

def get_prob(model,x):
    return np.asarray(model.predict_proba(x)[:,1], dtype=float)

# --------- GPU detection and actual XGBoost GPU verification ---------
if FAST:
    DEVICE = 'cpu'
else:
    info = subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True)
    if info.returncode:
        raise RuntimeError('Kaggle GPU not enabled. Set Accelerator = GPU, then rerun.')
    DEVICE = 'cuda'
    print('NVIDIA:',info.stdout.strip())
    toy = xgb.XGBClassifier(n_estimators=2,device='cuda',tree_method='hist',
                            objective='binary:logistic')
    toy.fit(np.arange(40,dtype='float32').reshape(20,2),np.r_[np.zeros(10),np.ones(10)])
    configured = json.loads(toy.get_booster().save_config())['learner']['generic_param']['device']
    if not str(configured).startswith('cuda'):
        raise RuntimeError(f'CUDA was not used by XGBoost: {configured}')
    print('XGBoost GPU verified:',configured)

# --------- New benchmark dataset, fixed development/test split ---------
df = generate(N,SEED,noise=1.0)
df.to_csv(OUT/'synthetic_ckd_new_generator.csv',index=False)
X = feat(df); y = df.CKD.astype('int8')
X_dev,X_test,y_dev,y_test=train_test_split(X,y,test_size=.20,stratify=y,random_state=SEED)
X_tr,X_val,y_tr,y_val=train_test_split(X_dev,y_dev,test_size=.20,stratify=y_dev,random_state=SEED+1)
# 64% training, 16% validation, 20% untouched test from the 100k collection.
print('Split:',len(X_tr),'train,',len(X_val),'validation,',len(X_test),'test')
print('Label distribution:',y.value_counts().sort_index().to_dict())

# --------- Manuscript's stated XGBoost + ADASYN control ---------
MANUSCRIPT = dict(n_estimators=(70 if FAST else 500),max_depth=6,
                  learning_rate=.05,subsample=.80,colsample_bytree=.75,
                  min_child_weight=3,scale_pos_weight=1.25)
models = {}; val_probs = {}; thresholds = {}; model_info={}
def fit_candidate(name,model,xt=X_tr,xv=X_val):
    print('Fitting:',name,flush=True)
    model.fit(xt,y_tr)
    pv = get_prob(model,xv)
    models[name] = model; val_probs[name] = pv
    thresholds[name] = acc_threshold(y_val,pv)
    sc = metrics(y_val,pv,thresholds[name])
    model_info[name] = {'validation_accuracy':sc['accuracy'],
                        'validation_auc':sc['roc_auc'], 'threshold':thresholds[name]}
    print(f'  validation accuracy={sc["accuracy"]:.4f} AUC={sc["roc_auc"]:.4f} '
          f'threshold={thresholds[name]:.3f}',flush=True)

fit_candidate('Manuscript XGB + ADASYN', xgb_pipe(MANUSCRIPT,adasyn=True))
fit_candidate('Vanilla XGBoost (raw 11)',xgb_pipe(MANUSCRIPT),X_tr[RAW],X_val[RAW])

# --------- GPU XGBoost five-fold CV over predefined options ---------
configs = [
 {'n_estimators':550,'max_depth':3,'learning_rate':.045,'min_child_weight':3,
  'subsample':.90,'colsample_bytree':.90,'reg_lambda':3,'reg_alpha':0},
 {'n_estimators':650,'max_depth':5,'learning_rate':.035,'min_child_weight':4,
  'subsample':.85,'colsample_bytree':.85,'reg_lambda':5,'reg_alpha':.1},
 {'n_estimators':450,'max_depth':4,'learning_rate':.060,'min_child_weight':2,
  'subsample':.80,'colsample_bytree':.85,'reg_lambda':2,'reg_alpha':.2},
]
if FAST:
    configs=[{**configs[0],'n_estimators':40}]
cv=StratifiedKFold(n_splits=(2 if FAST else 5),shuffle=True,random_state=SEED)
cv_rows=[]
for k,cfg in enumerate(configs,1):
    aucs=[]
    for train_i,valid_i in cv.split(X_tr,y_tr):
        m=xgb_pipe(cfg)
        m.fit(X_tr.iloc[train_i],y_tr.iloc[train_i])
        q=get_prob(m,X_tr.iloc[valid_i])
        aucs.append(roc_auc_score(y_tr.iloc[valid_i],q))
    cv_rows.append({'config':k,'mean_auc':float(np.mean(aucs)),
                    'sd_auc':float(np.std(aucs,ddof=1)), 'params':json.dumps(cfg)})
    print(f'GPU XGBoost config {k}: {np.mean(aucs):.5f} CV AUC')
cv_results=pd.DataFrame(cv_rows).sort_values('mean_auc',ascending=False)
cv_results.to_csv(OUT/'five_fold_cv.csv',index=False)
BEST_CONFIG=configs[int(cv_results.iloc[0]['config'])-1]
fit_candidate('Tuned GPU XGBoost',xgb_pipe(BEST_CONFIG))
ratio = float((y_tr==0).sum()/(y_tr==1).sum())
fit_candidate('Tuned XGBoost + class weighting',xgb_pipe({**BEST_CONFIG,'scale_pos_weight':ratio}))
fit_candidate('Tuned XGBoost + ADASYN',xgb_pipe(BEST_CONFIG,adasyn=True))

# --------- Alternative classifiers on EXACT SAME records ---------
fit_candidate('Regularized Logistic Regression',
              make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=1500,random_state=SEED)))
fit_candidate('Random Forest',RandomForestClassifier(
    n_estimators=(40 if FAST else 250),min_samples_leaf=3,max_features='sqrt',
    n_jobs=-1,random_state=SEED))
fit_candidate('LightGBM (CPU)',LGBMClassifier(
    n_estimators=(70 if FAST else 550),num_leaves=15,learning_rate=.035,
    colsample_bytree=.85,subsample=.9,subsample_freq=1,reg_lambda=3,
    random_state=SEED,device_type='cpu',n_jobs=2,verbosity=-1))
try:
    cb = CatBoostClassifier(iterations=(75 if FAST else 650),depth=5,
          learning_rate=.045,loss_function='Logloss',eval_metric='AUC',
          random_seed=SEED,verbose=False,allow_writing_files=False,
          task_type=('CPU' if FAST else 'GPU'),devices='0')
    fit_candidate('CatBoost GPU' if not FAST else 'CatBoost CPU',cb)
except Exception as e:
    warnings.warn('CatBoost GPU unavailable; falling back to CPU: '+str(e)[:250])
    cb = CatBoostClassifier(iterations=650,depth=5,learning_rate=.045,
          loss_function='Logloss',random_seed=SEED,verbose=False,
          allow_writing_files=False,task_type='CPU',thread_count=2)
    fit_candidate('CatBoost CPU fallback',cb)

# --------- Frozen validation-only selection ---------
val_table=pd.DataFrame([{'model':n,**v} for n,v in model_info.items()])
val_table=val_table.sort_values(['validation_accuracy','validation_auc'],ascending=False)
val_table.to_csv(OUT/'validation_model_selection.csv',index=False)
CHOSEN=str(val_table.iloc[0]['model'])
print('\nSelected on validation ALONE:',CHOSEN,'threshold',thresholds[CHOSEN])

# --------- Evaluate all PRE-DECLARED candidates once on locked test ---------
results=[]; test_probs={}
for name,model in models.items():
    input_x = X_test[RAW] if name=='Vanilla XGBoost (raw 11)' else X_test
    prob = get_prob(model,input_x)
    test_probs[name]=prob
    results.append({'model':name,'threshold':thresholds[name],
                    'selected_by_validation':name==CHOSEN,
                    **metrics(y_test,prob,thresholds[name])})
# For explicit comparison, also keep the fixed 0.5 manuscript baseline.
control_name='Manuscript XGB + ADASYN'
results.append({'model':'Manuscript baseline (fixed 0.5)','threshold':.5,
                'selected_by_validation':False,
                **metrics(y_test,test_probs[control_name],.5)})
test_table=pd.DataFrame(results).sort_values('accuracy',ascending=False)
test_table.to_csv(OUT/'heldout_test_comparison.csv',index=False)
print('\nLOCKED TEST RESULTS (model was selected on validation, not here):')
print(test_table[['model','accuracy','roc_auc','f1_ckd','sensitivity','specificity','selected_by_validation']].to_string(index=False))

# --------- Independent new-seed external-cohort tests ---------
external_rows=[]
for regime,noise in [('same_generator_new_seed',1.0),('harder_noisy_cohort',1.3)]:
    ext=generate(N_EXTERNAL,SEED+150,noise=noise)
    ex=feat(ext); yy=ext.CKD
    for name in [control_name,CHOSEN]:
        inp=ex[RAW] if name=='Vanilla XGBoost (raw 11)' else ex
        pr=get_prob(models[name],inp)
        external_rows.append({'cohort':regime,'model':name,
             'threshold':thresholds[name],**metrics(yy,pr,thresholds[name])})
external_table=pd.DataFrame(external_rows)
external_table.to_csv(OUT/'independent_cohort_comparison.csv',index=False)
print('\nINDEPENDENT NEW-SEED COHORT RESULTS:')
print(external_table[['cohort','model','accuracy','roc_auc','f1_ckd']].to_string(index=False))

# --------- Paired bootstrap uncertainty for selected vs control ---------
r=np.random.default_rng(SEED+88)
a=(test_probs[CHOSEN]>=thresholds[CHOSEN])==np.asarray(y_test)
b=(test_probs[control_name]>=thresholds[control_name])==np.asarray(y_test)
deltas=[]
for _ in range(300 if FAST else 1000):
    ids=r.integers(0,len(y_test),len(y_test))
    deltas.append(float(a[ids].mean()-b[ids].mean()))
ci=np.quantile(deltas,[.025,.975])
print(f'Paired accuracy difference chosen - control: {np.mean(a)-np.mean(b):+.4f}; '
      f'95% bootstrap CI [{ci[0]:+.4f},{ci[1]:+.4f}]')

# --------- Figures: ROC and confusion matrix ---------
plt.figure(figsize=(8,6))
for name in dict.fromkeys([control_name,CHOSEN,'Tuned GPU XGBoost','Regularized Logistic Regression']):
    p=test_probs[name]; fpr,tpr,_=roc_curve(y_test,p)
    plt.plot(fpr,tpr,label=f'{name}: AUC={roc_auc_score(y_test,p):.3f}')
plt.plot([0,1],[0,1],'k--',alpha=.5)
plt.xlabel('False-positive rate');plt.ylabel('True-positive rate')
plt.title('Held-out CKD benchmark: ROC curves');plt.legend(fontsize=8)
plt.tight_layout();plt.savefig(OUT/'ROC_comparison.png',dpi=220);plt.close()
selected_pred=(test_probs[CHOSEN]>=thresholds[CHOSEN]).astype(int)
cm=confusion_matrix(y_test,selected_pred,labels=[0,1])
plt.figure(figsize=(5.6,4.7));plt.imshow(cm,cmap='Blues');plt.colorbar()
plt.xticks([0,1],['Non-CKD','CKD']);plt.yticks([0,1],['Non-CKD','CKD'])
plt.xlabel('Predicted');plt.ylabel('Synthetic reference label')
for i in range(2):
    for j in range(2): plt.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=12)
plt.title('Validation-selected model: '+CHOSEN)
plt.tight_layout();plt.savefig(OUT/'selected_confusion_matrix.png',dpi=220);plt.close()

# --------- Explain XGBoost component only; not a blend/other classifier ---------
try:
    xgb_model=models['Tuned GPU XGBoost']
    idx=np.random.default_rng(SEED).choice(len(X_test),min(1000,len(X_test)),replace=False)
    z=xgb_model.named_steps['scale'].transform(X_test.iloc[idx]).astype('float32')
    booster=xgb_model.named_steps['model'].get_booster()
    contributions=booster.predict(xgb.DMatrix(z),pred_contribs=True)
    importance=np.abs(contributions[:,:-1]).mean(axis=0)
    shap_df=pd.DataFrame({'feature':X_test.columns,'mean_abs_SHAP':importance})
    shap_df.sort_values('mean_abs_SHAP',ascending=False).to_csv(OUT/'xgboost_SHAP_importance.csv',index=False)
    shap_df=shap_df.sort_values('mean_abs_SHAP')
    plt.figure(figsize=(9,5));plt.barh(shap_df.feature,shap_df.mean_abs_SHAP)
    plt.xlabel('Mean absolute TreeSHAP on raw model output')
    plt.title('Tuned GPU XGBoost feature contributions')
    plt.tight_layout();plt.savefig(OUT/'xgboost_SHAP_importance.png',dpi=220);plt.close()
except Exception as e:
    warnings.warn('SHAP export was not available: '+str(e))

# --------- Save results, models, generator assumptions and program ---------
joblib.dump(models[control_name],OUT/'manuscript_method_reimplementation.joblib',compress=3)
joblib.dump(models[CHOSEN],OUT/'validation_selected_model.joblib',compress=3)
summary={'meaning':'NEW synthetic benchmark, NOT original manuscript data',
         'seed':SEED,'records':N,'external_records':N_EXTERNAL,
         'train':len(X_tr),'validation':len(X_val),'test':len(X_test),
         'generator_noise':'1.0 primary and 1.3 shifted-noise external cohort',
         'target_generation':'latent CKD status drawn first, then biomarker measurements sampled conditional on status',
         'selected_model':CHOSEN,'selection_rule':'maximum validation accuracy; tie-break validation ROC-AUC',
         'selected_threshold':thresholds[CHOSEN],
         'paired_test_accuracy_difference_selected_minus_manuscript_control':float(a.mean()-b.mean()),
         'paired_accuracy_bootstrap_95pct_ci':[float(ci[0]),float(ci[1])],
         'manuscript_reported_accuracy':.8637,'manuscript_reported_auc':.9425,
         'warning':'These manuscript figures are NOT results on this new dataset; do not claim direct numerical replication.',
         'runtime_seconds':round(time.time()-START,1),
         'software':{'python':sys.version.split()[0],'xgboost':xgb.__version__}}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
(OUT/'README.txt').write_text(
    'NEW SYNTHETIC CKD BENCHMARK. The original ckd_big_data.csv and its original '
    'simulation rule were not available. All test comparisons here are between '
    'algorithms on this newly generated dataset. The labels are simulated, not '
    'patient diagnoses. Do not treat exceeding 86.37% on these records as '
    'reproducing or surpassing the manuscript. Validation was used for model '
    'selection and thresholds; the test set was not used for tuning.\n',encoding='utf-8')
try:
    ip = get_ipython()
    matches = [c for c in ip.history_manager.input_hist_raw
               if '# CKD SINGLE-CELL KAGGLE EXPERIMENT' in c and 'def generate(' in c]
    cell = max(matches, key=len) if matches else ''
except (NameError, AttributeError):
    cell = Path(__file__).read_text(encoding='utf-8') if '__file__' in globals() else ''
if cell:
    (OUT/'CKD_Experiment_Program.py').write_text(cell,encoding='utf-8')
    notebook={'cells':[{'cell_type':'code','execution_count':None,'metadata':{},
                         'outputs':[],'source':cell.splitlines(keepends=True)}],
              'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
              'nbformat':4,'nbformat_minor':5}
    (OUT/'CKD_Experiment_One_Cell.ipynb').write_text(json.dumps(notebook),encoding='utf-8')
else:
    print('Program source not in cell history; save your Kaggle notebook separately.')
zip_path=ROOT/'CKD_Independent_Benchmark.zip'
with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zf:
    for f in OUT.rglob('*'):
        if f.is_file(): zf.write(f,f.relative_to(ROOT))
print('\nDONE. Selected:',CHOSEN,'| test accuracy:',metrics(y_test,test_probs[CHOSEN],thresholds[CHOSEN])['accuracy'])
print('Outputs:',OUT,'\nZIP:',zip_path,'\nElapsed:',round(time.time()-START,1),'seconds')
try:
    from IPython.display import display,FileLink
    display(FileLink(str(zip_path)))
except ImportError:
    pass