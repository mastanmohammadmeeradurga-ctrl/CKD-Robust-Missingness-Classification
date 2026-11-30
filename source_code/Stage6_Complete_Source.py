# CKD STAGE 6 -- SINGLE KAGGLE CELL: robust, constraint-guided CKD benchmark
# Paste the ENTIRE file into one cell (Cell 6), after your earlier cells.
# A labeled real CKD CSV under /kaggle/input is preferred. If none exists,
# the experiment reuses/recreates Stage 5's simulation -- never clinical validation.

import sys, subprocess, importlib.util, os, re, json, zipfile, warnings, time, shutil
from pathlib import Path
for mod, pkg in [('imblearn','imbalanced-learn'), ('xgboost','xgboost'), ('joblib','joblib')]:
    if importlib.util.find_spec(mod) is None:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import xgboost as xgb
from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
                             confusion_matrix, brier_score_loss, roc_curve)
from scipy.stats import binomtest

# Optional: set a specific real-data CSV here. For UCI CKD data, the target
# may be named 'classification'; for other sets, use 'CKD', 'target', etc.
CKD_REAL_DATA_CSV = os.environ.get('CKD_REAL_DATA_CSV', '')  # or set '/kaggle/input/ckd-data/kidney_disease.csv'
CKD_STAGE6_FAST = bool(int(os.environ.get('CKD_STAGE6_FAST', '0')))  # smoke test only
CKD_SEED = 20261127
CKD_ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('/mnt/data')
CKD_OUT6 = CKD_ROOT / 'CKD_Stage6_Robust_Constrained'
# Re-running this cell starts a fresh Stage 6 result folder; older stages are untouched.
if CKD_OUT6.exists(): shutil.rmtree(CKD_OUT6)
CKD_OUT6.mkdir(parents=True, exist_ok=True)


def run_ckd_stage6():
    t0 = time.time()
    rng = np.random.default_rng(CKD_SEED)
    n_sim = 4000 if CKD_STAGE6_FAST else 100000
    cohort_n = 1500 if CKD_STAGE6_FAST else 20000
    trees = 55 if CKD_STAGE6_FAST else 400
    n_bags = 2 if CKD_STAGE6_FAST else 3

    def sigmoid(z):
        return 1. / (1. + np.exp(-np.clip(z, -35, 35)))

    # Same Stage-5 generator/seed: designed solely for simulated-method comparisons.
    def stage5_simulator(n, seed, noise=1.0):
        r = np.random.default_rng(seed)
        age = np.clip(np.rint(r.normal(54,16,n)),18,90).astype(int)
        male = r.binomial(1,.49,n)
        diab = r.binomial(1,sigmoid(-1.15+.027*(age-50)),n)
        htn = r.binomial(1,sigmoid(-.4+.033*(age-50)+.55*diab),n)
        latent = r.normal(0,1,n)
        prob = sigmoid(-.65+.018*(age-50)+.8*diab+.55*htn+.34*latent)
        ckd = r.binomial(1,prob,n).astype(int)
        egfr = np.clip(99-(24+5*diab)*ckd-.22*(age-50)-4*diab+r.normal(0,16*noise,n),8,150)
        cr = np.clip(.85+.50*ckd+.16*ckd*diab+.008*(age-50)+.10*male+
                     r.normal(0,.27*noise,n),.3,6)
        bun = np.clip(14+12*ckd+2.4*diab+r.normal(0,9*noise,n),3,95)
        sbp = np.clip(118+.35*(age-50)+15*htn+4*ckd*htn+
                      r.normal(0,14*noise,n),80,220)
        dbp = np.clip(77+.12*(age-50)+9*htn+r.normal(0,9*noise,n),45,135)
        hb = np.clip(14.2+.65*male-1.1*ckd-.3*diab+
                     r.normal(0,1.25*noise,n),6,20)
        serum_alb = np.clip(4.15-.32*ckd-.1*diab+
                            r.normal(0,.40*noise,n),1.5,5.8)
        return pd.DataFrame({'Age':age,'Gender':np.where(male==1,'M','F'),
            'Serum_Creatinine':cr,'BUN':bun,'eGFR':egfr,'Systolic_BP':sbp,
            'Diastolic_BP':dbp,'Hemoglobin':hb,'Albumin':serum_alb,
            'Diabetes':diab,'Hypertension':htn,'CKD':ckd})

    def find_real_ckd_csv():
        if CKD_REAL_DATA_CSV:
            p = Path(CKD_REAL_DATA_CSV)
            if not p.is_file():
                raise FileNotFoundError('Explicit CKD_REAL_DATA_CSV does not exist: '+str(p))
            return p
        folder = Path('/kaggle/input')
        if not folder.exists(): return None
        choices = [p for p in folder.rglob('*.csv')
                   if ('kidney' in str(p).lower() or 'ckd' in str(p).lower())
                   and p.stat().st_size < 200_000_000]
        for p in sorted(choices):
            try:
                header = pd.read_csv(p, nrows=3).columns.str.strip().str.lower().tolist()
                if any(c in header for c in ['ckd','classification','target','class','label']):
                    return p
            except Exception: continue
        return None

    def normalize_real_csv(p):
        d = pd.read_csv(p, low_memory=False)
        d.columns = [str(c).strip() for c in d.columns]
        target_candidates=['classification','CKD','ckd','Class','class','target','Target','label','Label']
        target=next((c for c in target_candidates if c in d.columns),None)
        if not target:
            raise ValueError('Real CKD CSV needs a target column (CKD/classification/class/target/label).')
        raw = d[target].astype(str).str.lower().str.replace(r'\s+','',regex=True)
        labels = raw.map({'ckd':1,'notckd':0,'nonckd':0,'1':1,'0':0,
                          'true':1,'false':0,'yes':1,'no':0,'positive':1,'negative':0,
                          'ckd=1':1,'ckd=0':0})
        keep = labels.notna()
        if keep.sum() < 100 or labels[keep].nunique()!=2:
            raise ValueError('Target values not recognized, insufficient rows, or only one CKD class.')
        d = d.loc[keep].reset_index(drop=True)
        y = labels.loc[keep].astype('int8').reset_index(drop=True)
        features = d.drop(columns=[target]).copy()
        features = features.loc[:,~features.columns.str.lower().isin(['id','patient_id','index','unnamed: 0'])]
        features = features.replace(['?', '\t?', 'nan', 'None',''],np.nan)
        features = features.apply(lambda col: col.str.strip() if col.dtype=='object' else col)
        features = features.replace(['?', 'nan','None',''],np.nan)
        for c in features.columns:
            if features[c].dtype=='object':
                v=pd.to_numeric(features[c],errors='coerce')
                if v.notna().sum() >= max(3, .8*features[c].notna().sum()):
                    features[c]=v
        features=features.loc[:,features.isna().mean()<.85]
        features=features.loc[:,features.nunique(dropna=True)>1]
        if features.shape[1] < 3: raise ValueError('Real dataset has fewer than 3 usable features.')
        return features,y

    raw_cols=['Age','Gender','Serum_Creatinine','BUN','eGFR','Systolic_BP',
              'Diastolic_BP','Hemoglobin','Albumin','Diabetes','Hypertension']

    def make_sim_features(d, kind):
        x=d[raw_cols].copy()
        x['Gender']=x['Gender'].map({'F':0,'M':1,'f':0,'m':1}).astype(float)
        x=x.astype('float32')
        if kind in ('baseline','logistic'):
            x['Creatinine_BUN_Ratio']=x['Serum_Creatinine']/x['BUN'].clip(lower=1e-5)
            x['BP_Product']=x['Systolic_BP']*x['Diastolic_BP']/1000.
        if kind=='logistic':
            x['Pulse_Pressure']=x['Systolic_BP']-x['Diastolic_BP']
            x['Mean_Arterial_Pressure']=(x['Systolic_BP']+2*x['Diastolic_BP'])/3.
            x['BUN_to_eGFR']=x['BUN']/x['eGFR'].clip(lower=1.)
            x['Creatinine_to_eGFR']=x['Serum_Creatinine']/x['eGFR'].clip(lower=1.)
            x['eGFR_by_Age']=x['eGFR']/x['Age'].clip(lower=18.)
            x['Anemia_Renal_Interaction']=x['Hemoglobin']*x['eGFR']/100.
            x['Diabetes_Hypertension']=x['Diabetes']*x['Hypertension']
            x['Creatinine_BUN_Interaction']=x['Serum_Creatinine']*x['BUN']
        if kind=='robust':
            # No features derived from constrained renal markers: the constraint
            # therefore applies to those markers while other inputs are held fixed.
            x['Pulse_Pressure']=x['Systolic_BP']-x['Diastolic_BP']
            x['Mean_Arterial_Pressure']=(x['Systolic_BP']+2*x['Diastolic_BP'])/3.
        return x.astype('float32')

    real_path = find_real_ckd_csv()
    if real_path:
        real_features,y=normalize_real_csv(real_path)
        # One-hot encoding is unsupervised; columns are determined before label-based splits.
        real_x=pd.get_dummies(real_features,dummy_na=True,dtype='float32')
        real_x.columns=[re.sub(r'[^0-9a-zA-Z_]+','_',str(c)).strip('_') for c in real_x.columns]
        real_x=real_x.loc[:,~real_x.columns.duplicated()]
        def convert(df,kind): return real_x.loc[df.index].copy()
        all_records=real_features.copy()
        all_records.index = np.arange(len(real_features))
        real_x.index=all_records.index
        label=y.to_numpy('int8')
        synthetic=False
        source=f'User-provided CKD-labeled CSV (label provenance not independently verified): {real_path}'
    else:
        prior=CKD_ROOT/'CKD_Independent_Benchmark'/'synthetic_ckd_new_generator.csv'
        if prior.is_file() and not CKD_STAGE6_FAST:
            all_records=pd.read_csv(prior)
            if not set(raw_cols+['CKD']).issubset(all_records.columns) or len(all_records)!=n_sim:
                all_records=stage5_simulator(n_sim,CKD_SEED)
        else:
            all_records=stage5_simulator(n_sim,CKD_SEED)
        label=all_records.CKD.to_numpy('int8')
        synthetic=True
        source='Stage 5 synthetic generator, fixed seed (NOT clinical validation)'
        def convert(df,kind): return make_sim_features(df,kind)
    print('\nSTAGE 6 DATA:',source,'| N=',len(label), '| CKD prevalence=',round(label.mean(),4),flush=True)
    print('Models: manuscript-style XGB+ADASYN / strong Logistic Regression / robust constrained XGBoost',flush=True)

    indices=np.arange(len(label))
    if synthetic:
        dev,unused=train_test_split(indices,test_size=.2,random_state=CKD_SEED,stratify=label)
        itr,ival=train_test_split(dev,test_size=.2,random_state=CKD_SEED+1,stratify=label[dev])
        itest=None # Previous benchmark test is NEVER used again.
    else:
        dev,itest=train_test_split(indices,test_size=.2,random_state=CKD_SEED+704,stratify=label)
        itr,ival=train_test_split(dev,test_size=.2,random_state=CKD_SEED+705,stratify=label[dev])
    print('Train:',len(itr),'Validation:',len(ival),'Untouched real test:' if not synthetic else 'Prior test excluded:',
          len(itest) if itest is not None else len(unused),flush=True)

    def take(idx,kind):
        if synthetic: return convert(all_records.iloc[idx],kind).reset_index(drop=True)
        return convert(all_records.iloc[idx],kind).reset_index(drop=True)
    train_sets={name:take(itr,name) for name in ['baseline','logistic','robust']}
    val_sets={name:take(ival,name) for name in ['baseline','logistic','robust']}
    ytrain,yval=label[itr],label[ival]

    numeric_lab={'Serum_Creatinine','BUN','eGFR','Systolic_BP','Diastolic_BP',
                 'Hemoglobin','Albumin','sc','bu','hemo','bp','sg','bgr','sod','pot','pcv','wc','rc'}
    mask_cols=[c for c in train_sets['robust'].columns if c in numeric_lab]
    if not mask_cols:
        mask_cols=[c for c in train_sets['robust'].columns
                   if c.lower() not in ['diabetes','hypertension','gender','age']
                   and not c.lower().endswith('_missing')][:8]
    print('Lab features eligible for missingness stress:',mask_cols)

    def constrain(cols):
        # Only selected conditional directions: no global clinical diagnostic claim.
        directions={'Serum_Creatinine':1,'eGFR':-1,'BUN':1,
                    'sc':1,'bu':1,'al':1,'sg':-1}
        return {c:directions[c] for c in cols if c in directions}
    monotone=constrain(train_sets['robust'].columns)
    print('Monotonic features:',monotone)

    device='cpu'
    if not CKD_STAGE6_FAST:
        try:
            smi=subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True)
            if smi.returncode==0:
                probe=xgb.XGBClassifier(n_estimators=2,device='cuda',tree_method='hist')
                probe.fit(np.arange(40,dtype='float32').reshape(20,2),np.r_[np.zeros(10),np.ones(10)])
                config=json.loads(probe.get_booster().save_config())['learner']['generic_param']['device']
                if str(config).startswith('cuda'): device='cuda'
        except Exception as exc: print('GPU probe issue, using CPU:',str(exc)[:100])
    print('XGBoost device:',device)

    paper_cfg=dict(n_estimators=(65 if CKD_STAGE6_FAST else 500), max_depth=6,
        learning_rate=.05,subsample=.8,colsample_bytree=.75,min_child_weight=3,
        scale_pos_weight=1.25, objective='binary:logistic',eval_metric='logloss',
        tree_method='hist',device=device,random_state=CKD_SEED,n_jobs=2)
    baseline=ImbPipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
        ('scale',StandardScaler()),('adasyn',ADASYN(random_state=CKD_SEED,n_neighbors=5)),
        ('model',xgb.XGBClassifier(**paper_cfg))])
    print('Training fixed XGBoost + ADASYN baseline...',flush=True)
    try:
        baseline.fit(train_sets['baseline'],ytrain)
        baseline_status='adasyn_used'
    except ValueError as err:
        warnings.warn('ADASYN could not resample this dataset; fallback uses no ADASYN: '+str(err)[:200])
        baseline=ImbPipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
            ('scale',StandardScaler()),('model',xgb.XGBClassifier(**paper_cfg))])
        baseline.fit(train_sets['baseline'],ytrain)
        baseline_status='adasyn_failed_fallback_without_resampling'

    logistic=Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
        ('scale',StandardScaler()),('model',LogisticRegression(C=.3,max_iter=1700,
        random_state=CKD_SEED))])
    print('Training strong Logistic Regression...',flush=True)
    logistic.fit(train_sets['logistic'],ytrain)

    # Derived values must NOT reveal measurements that a missingness stress test
    # intentionally masks. Always recompute them *after* masking the raw inputs.
    def refresh_derived(x):
        z=x.copy()
        if {'Serum_Creatinine','BUN'}.issubset(z.columns):
            if 'Creatinine_BUN_Ratio' in z:
                z['Creatinine_BUN_Ratio']=z['Serum_Creatinine']/z['BUN'].clip(lower=1e-5)
            if 'Creatinine_BUN_Interaction' in z:
                z['Creatinine_BUN_Interaction']=z['Serum_Creatinine']*z['BUN']
        if {'Systolic_BP','Diastolic_BP'}.issubset(z.columns):
            a,b=z['Systolic_BP'],z['Diastolic_BP']
            if 'BP_Product' in z: z['BP_Product']=a*b/1000.
            if 'Pulse_Pressure' in z: z['Pulse_Pressure']=a-b
            if 'Mean_Arterial_Pressure' in z: z['Mean_Arterial_Pressure']=(a+2*b)/3.
        if {'BUN','eGFR'}.issubset(z.columns) and 'BUN_to_eGFR' in z:
            z['BUN_to_eGFR']=z['BUN']/z['eGFR'].clip(lower=1.)
        if {'Serum_Creatinine','eGFR'}.issubset(z.columns) and 'Creatinine_to_eGFR' in z:
            z['Creatinine_to_eGFR']=z['Serum_Creatinine']/z['eGFR'].clip(lower=1.)
        if {'Age','eGFR'}.issubset(z.columns) and 'eGFR_by_Age' in z:
            z['eGFR_by_Age']=z['eGFR']/z['Age'].clip(lower=18.)
        if {'Hemoglobin','eGFR'}.issubset(z.columns) and 'Anemia_Renal_Interaction' in z:
            z['Anemia_Renal_Interaction']=z['Hemoglobin']*z['eGFR']/100.
        return z

    def apply_missing(frame,rate,seed):
        x=frame.copy()
        if rate<=0: return x
        r=np.random.default_rng(seed)
        for col in mask_cols:
            if col in x:
                visible=x[col].notna().to_numpy()
                mask=(r.random(len(x))<rate)&visible
                x.loc[mask,col]=np.nan
            else:
                # Consume the same RNG draws for a shared per-feature mask across models.
                r.random(len(x))
        return refresh_derived(x)

    # Augment only the training data, not the validation or held-out data.
    # Different random masks are sampled for each bag, permitting uncertainty analysis.
    print('Training missingness-augmented, monotonic-constrained XGBoost ensemble...',flush=True)
    robust_bags=[]
    for j in range(n_bags):
        chunks=[train_sets['robust'],
                apply_missing(train_sets['robust'],.08,CKD_SEED+201+j),
                apply_missing(train_sets['robust'],.18,CKD_SEED+301+j)]
        xa=pd.concat(chunks,ignore_index=True)
        ya=np.tile(ytrain,len(chunks))
        model=xgb.XGBClassifier(n_estimators=trees,max_depth=4,learning_rate=.045,
            subsample=.88,colsample_bytree=.88,min_child_weight=4,
            reg_lambda=6.,reg_alpha=.18, objective='binary:logistic',
            tree_method='hist',device=device,eval_metric='logloss',
            monotone_constraints=monotone,random_state=CKD_SEED+400+j,n_jobs=2)
        model.fit(xa,ya)
        robust_bags.append(model)
        print('  Robust bag',j+1,'/',n_bags,'trained',flush=True)

    def get_prob(name,frames):
        if name=='XGB_ADASYN': return baseline.predict_proba(frames['baseline'])[:,1]
        if name=='Logistic_Regression': return logistic.predict_proba(frames['logistic'])[:,1]
        stack=np.column_stack([m.predict_proba(frames['robust'])[:,1] for m in robust_bags])
        if name=='Robust_Constrained_XGB': return stack.mean(axis=1)
        if name=='Robust_XGB_LR_Blend':
            return .65*stack.mean(axis=1)+.35*logistic.predict_proba(frames['logistic'])[:,1]
        raise ValueError(name)

    candidates=['XGB_ADASYN','Logistic_Regression','Robust_Constrained_XGB','Robust_XGB_LR_Blend']
    def metrics(y,p,threshold):
        pred=(p>=threshold).astype('int8')
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        return dict(accuracy=float(accuracy_score(y,pred)),roc_auc=float(roc_auc_score(y,p)),
                    CKD_F1=float(f1_score(y,pred,zero_division=0)),
                    sensitivity=float(tp/(tp+fn)) if tp+fn else float('nan'),
                    specificity=float(tn/(tn+fp)) if tn+fp else float('nan'),
                    CKD_precision=float(precision_score(y,pred,zero_division=0)),
                    brier=float(brier_score_loss(y,p)),
                    TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))
    def threshold_on_validation(y,p):
        grid=np.arange(.30,.701,.01)
        scr=np.array([np.mean((p>=t)==y) for t in grid])
        choices=np.flatnonzero(scr>=scr.max()-1e-12)
        return float(grid[choices[np.argmin(np.abs(grid[choices]-.5))]])

    val_prob={k:get_prob(k,val_sets) for k in candidates}
    threshold={k:threshold_on_validation(yval,val_prob[k]) for k in candidates}
    val_tables=[]
    for k in candidates:
        one=dict(model=k,threshold=threshold[k],**metrics(yval,val_prob[k],threshold[k]))
        # Primary development score prioritizes clean accuracy; stress is secondary.
        def stress_frames(rate,seed):
            return {kind:apply_missing(frame,rate,seed)
                    for kind,frame in val_sets.items()}
        p10=get_prob(k,stress_frames(.10,CKD_SEED+511))
        p20=get_prob(k,stress_frames(.20,CKD_SEED+512))
        one['missing10_accuracy']=metrics(yval,p10,threshold[k])['accuracy']
        one['missing20_accuracy']=metrics(yval,p20,threshold[k])['accuracy']
        one['selection_score']=.65*one['accuracy']+.20*one['missing10_accuracy']+.15*one['missing20_accuracy']
        val_tables.append(one)
    validation=pd.DataFrame(val_tables).sort_values(['selection_score','accuracy','roc_auc'],ascending=False)
    validation.to_csv(CKD_OUT6/'validation_model_selection.csv',index=False)
    chosen=validation.iloc[0].model
    print('\nFROZEN VALIDATION SELECTION:\n', validation[['model','accuracy','missing10_accuracy',
          'missing20_accuracy','selection_score','roc_auc']].to_string(index=False),flush=True)
    print('Selected:',chosen,'| threshold:',threshold[chosen],flush=True)

    # Fresh cohorts NOT previously examined in Stages 1-5; no model refits afterward.
    if synthetic:
        cohorts=[]
        for s in (801,802):
            fresh=stage5_simulator(cohort_n,CKD_SEED+s)
            cohorts.append((f'new_seed_{s}',fresh,fresh.CKD.to_numpy('int8')))
        # Separate RNG streams ensure a distinct measurement-noise shift cohort.
        shifted=stage5_simulator(cohort_n,CKD_SEED+803,noise=1.30)
        cohorts.append(('shifted_measurement_noise',shifted,shifted.CKD.to_numpy('int8')))
    else:
        cohorts=[('untouched_real_test',all_records.iloc[itest].copy(),label[itest])]
    eval_rows=[]; predictions=[]; paired=[]
    first_cohort=None
    for cohort_i,(cohort_name,cohort_df,yy) in enumerate(cohorts):
        if synthetic: frames={name:convert(cohort_df,name).reset_index(drop=True)
                              for name in train_sets}
        else: frames={name:real_x.loc[cohort_df.index].reset_index(drop=True)
                      for name in train_sets}
        conditions=[('clean',0.) ,('10pct_missing',.10),('20pct_missing',.20)]
        for condition,rate in conditions:
            stress_seed=CKD_SEED+10000+cohort_i*100+int(rate*100)
            stres={kind:apply_missing(x,rate,stress_seed) for kind,x in frames.items()}
            scores={m:get_prob(m,stres) for m in candidates}
            for m,p in scores.items():
                met=metrics(yy,p,threshold[m])
                eval_rows.append(dict(cohort=cohort_name,condition=condition,
                    model=m,threshold=threshold[m],**met))
                if condition=='clean' and cohort_i==0:
                    predictions.append(pd.DataFrame({'row':np.arange(len(yy)),
                        'truth':yy,'model':m,'probability':p,
                        'prediction':(p>=threshold[m]).astype(int)}))
            if condition=='clean':
                # Predeclared model comparisons. Bootstrap CI and McNemar are paired.
                for comparator in ('XGB_ADASYN','Logistic_Regression'):
                    if chosen==comparator: continue
                    a=(scores[chosen]>=threshold[chosen])==yy
                    b=(scores[comparator]>=threshold[comparator])==yy
                    n10=int(np.sum(a & ~b)); n01=int(np.sum(~a & b))
                    z=np.random.default_rng(CKD_SEED+13000+cohort_i)
                    differences=np.empty(500 if CKD_STAGE6_FAST else 1600)
                    diff=a.astype('int8')-b.astype('int8')
                    for j in range(len(differences)):
                        ix=z.integers(0,len(diff),len(diff))
                        differences[j]=diff[ix].mean()
                    ci=np.quantile(differences,[.025,.975])
                    pv=float(binomtest(min(n10,n01),n10+n01,.5).pvalue) if n10+n01 else 1.
                    paired.append(dict(cohort=cohort_name,chosen=chosen,against=comparator,
                        delta_accuracy=float(diff.mean()),CI_low=float(ci[0]),
                        CI_high=float(ci[1]),mcnemar_p_unadjusted=pv,
                        selected_only_correct=n10,comparator_only_correct=n01))
            if cohort_i==0 and condition=='clean':
                first_cohort=(yy,scores)
    result=pd.DataFrame(eval_rows)
    result.to_csv(CKD_OUT6/'independent_accuracy_robustness.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(CKD_OUT6/'first_cohort_predictions.csv',index=False)
    pv_df=pd.DataFrame(paired)
    if len(pv_df):
        # Holm correction over the predeclared family of paired model tests.
        order=np.argsort(pv_df.mcnemar_p_unadjusted.to_numpy())
        adjusted=np.zeros(len(pv_df)); running=0.
        for rank,ix in enumerate(order):
            running=max(running,(len(order)-rank)*pv_df.iloc[ix].mcnemar_p_unadjusted)
            adjusted[ix]=min(1.,running)
        pv_df['mcnemar_p_holm']=adjusted
        pv_df.to_csv(CKD_OUT6/'paired_model_significance.csv',index=False)

    # Prediction-disagreement uncertainty: exploratory selective performance only.
    yy,first_probs=first_cohort
    if synthetic:
        source0=cohorts[0][1]
        first_x=convert(source0,'robust').reset_index(drop=True)
    else:
        first_x=real_x.loc[cohorts[0][1].index].reset_index(drop=True)
    bag_pred=np.column_stack([m.predict_proba(first_x)[:,1] for m in robust_bags])
    bag_var=bag_pred.std(axis=1)
    # Freeze uncertainty cutoff on validation before independent evaluation.
    val_bag=np.column_stack([m.predict_proba(val_sets['robust'])[:,1] for m in robust_bags])
    cutoff=float(np.quantile(val_bag.std(axis=1),.8))
    retain=bag_var<=cutoff
    diag={'retained_fraction':float(retain.mean()),
          'robust_model_accuracy_on_low_disagreement':float(np.mean(
              (bag_pred.mean(axis=1)[retain]>=threshold['Robust_Constrained_XGB'])==yy[retain])),
          'overall_robust_model_accuracy':float(np.mean(
              (bag_pred.mean(axis=1)>=threshold['Robust_Constrained_XGB'])==yy)),
          'note':'Disagreement cutoff fixed at the 80th percentile of VALIDATION disagreement, then applied to test. No clinical triage validation.'}
    (CKD_OUT6/'uncertainty_diagnostic.json').write_text(json.dumps(diag,indent=2))

    plt.figure(figsize=(8,5.5))
    for m in candidates:
        fpr,tpr,_=roc_curve(yy,first_probs[m])
        plt.plot(fpr,tpr,label=f'{m} (AUC {roc_auc_score(yy,first_probs[m]):.4f})')
    plt.plot([0,1],[0,1],'--',color='grey')
    plt.title('Fresh cohort A ROC' if synthetic else 'Untouched clinical test ROC')
    plt.xlabel('False-positive rate');plt.ylabel('True-positive rate')
    plt.legend(fontsize=7);plt.tight_layout();plt.savefig(CKD_OUT6/'ROC_clean.png',dpi=180);plt.close()
    summary_plot=result[result.condition.isin(['clean','20pct_missing'])]
    grp=summary_plot.groupby(['model','condition']).accuracy.mean().unstack()
    grp=grp.reindex(candidates)
    fig,ax=plt.subplots(figsize=(9,5))
    pos=np.arange(len(grp)); w=.36
    ax.bar(pos-w/2,grp['clean'],w,label='Clean')
    ax.bar(pos+w/2,grp['20pct_missing'],w,label='20% missing labs')
    ax.set_xticks(pos,grp.index,rotation=15,ha='right');ax.set_ylabel('Mean accuracy')
    ax.set_ylim(0,1);ax.set_title('Clean vs missing-lab robustness')
    ax.legend();fig.tight_layout();fig.savefig(CKD_OUT6/'robustness_comparison.png',dpi=180);plt.close(fig)
    # Model-specific SHAP contributions on the robust XGBoost constituent only.
    try:
        sample=first_x.iloc[:min(500,len(first_x))]
        contribution=robust_bags[0].get_booster().predict(xgb.DMatrix(sample),pred_contribs=True)
        importance=np.abs(contribution[:,:-1]).mean(axis=0)
        imp=pd.DataFrame({'feature':sample.columns,'mean_abs_SHAP_raw_margin':importance})
        imp=imp.sort_values('mean_abs_SHAP_raw_margin',ascending=False)
        imp.to_csv(CKD_OUT6/'robust_XGB_component_SHAP.csv',index=False)
        tmp=imp.head(15).iloc[::-1]
        plt.figure(figsize=(8,5));plt.barh(tmp.feature,tmp.mean_abs_SHAP_raw_margin)
        plt.xlabel('Mean absolute TreeSHAP (robust XGBoost component; raw margin)')
        plt.tight_layout();plt.savefig(CKD_OUT6/'robust_XGB_component_SHAP.png',dpi=180);plt.close()
    except Exception as err:
        print('SHAP component unavailable:',str(err)[:180])

    joblib.dump({'model':baseline,'features':list(train_sets['baseline'].columns),
                 'threshold':threshold['XGB_ADASYN']},CKD_OUT6/'baseline_XGB_ADASYN.joblib',compress=3)
    joblib.dump({'model':logistic,'features':list(train_sets['logistic'].columns),
                 'threshold':threshold['Logistic_Regression']},CKD_OUT6/'strong_logistic.joblib',compress=3)
    joblib.dump({'models':robust_bags,'features':list(train_sets['robust'].columns),
                 'threshold':threshold['Robust_Constrained_XGB'],
                 'monotone_constraints':monotone},CKD_OUT6/'robust_constrained_XGB_ensemble.joblib',compress=3)
    manifest={'dataset':source,'synthetic':synthetic,'n_records':len(label),'train':len(itr),
        'validation':len(ival),'test':len(itest) if itest is not None else None,
        'excluded_old_benchmark_test':len(unused) if synthetic else None,
        'selection_metric':'0.65*clean_accuracy + 0.20*missing10_accuracy + 0.15*missing20_accuracy, all validation-only',
        'selected_model':chosen,'candidate_thresholds':threshold,
        'baseline_status':baseline_status,'constraints':monotone,'masked_lab_features':mask_cols,
        'fresh_synthetic_seeds':[CKD_SEED+801,CKD_SEED+802,CKD_SEED+803] if synthetic else [],
        'scope':'Clinical records are observational; synthetic results are simulation-only. No CKD diagnosis is inferred from synthetic labels.',
        'novelty_note':'Methodological novelty must be established via literature review; this code does not by itself demonstrate novelty.',
        'runtime_seconds':round(time.time()-t0,1)}
    (CKD_OUT6/'summary.json').write_text(json.dumps(manifest,indent=2))
    (CKD_OUT6/'README.txt').write_text(
        'CKD STAGE 6. Single-cell, fixed train/validation partitions. Compared manuscript-style XGBoost+ADASYN, strong logistic regression, and robustness-augmented XGBoost with limited monotonic constraints. '
        'Selection occurred on validation data only; fresh synthetic cohorts or an untouched real test partition were used for evaluation. '
        'Clinical labels supplied by a real dataset are not independently verified here. The synthetic fallback does not constitute clinical validation. '
        'Accuracy changes must be compared on the same rows. The disagreement analysis is descriptive and not a validated medical triage rule.\n')
    try:
        inputs=get_ipython().history_manager.input_hist_raw
        matching=[s for s in inputs if '# CKD STAGE 6 -- SINGLE KAGGLE CELL' in s and 'def run_ckd_stage6' in s]
        if matching:
            code=max(matching,key=len)
            (CKD_OUT6/'Stage6_Complete_Source.py').write_text(code,encoding='utf-8')
            nb={'cells':[{'cell_type':'code','execution_count':None,'metadata':{},
                'outputs':[],'source':code.splitlines(keepends=True)}],
                'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
                'nbformat':4,'nbformat_minor':5}
            (CKD_OUT6/'Stage6_Complete_Source.ipynb').write_text(json.dumps(nb),encoding='utf-8')
    except Exception: pass
    if not (CKD_OUT6/'Stage6_Complete_Source.py').exists() and '__file__' in globals():
        (CKD_OUT6/'Stage6_Complete_Source.py').write_text(Path(__file__).read_text(),encoding='utf-8')
    out_zip=CKD_ROOT/'CKD_Stage6_Robust_Constrained.zip'
    with zipfile.ZipFile(out_zip,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in CKD_OUT6.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(CKD_ROOT))
    print('\nINDEPENDENT EVALUATION\n',result[['cohort','condition','model',
          'accuracy','roc_auc','CKD_F1','sensitivity','specificity']].to_string(index=False))
    if len(pv_df): print('\nPAIRED SIGNIFICANCE\n',pv_df.to_string(index=False))
    print('\nSTAGE 6 COMPLETE | selection:',chosen,'| ZIP:',out_zip,
          '| size MB:',round(out_zip.stat().st_size/1048576,2))
    try:
        from IPython.display import display,FileLink
        display(FileLink(str(out_zip)))
    except ImportError: pass
    return manifest

CKD_STAGE6_SUMMARY=run_ckd_stage6()