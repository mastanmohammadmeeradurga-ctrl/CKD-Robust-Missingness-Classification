# CKD STAGE 7 — SINGLE KAGGLE CELL: controlled ablation + paired robustness statistics
# Paste the ENTIRE file into one NEW Kaggle cell after Stages 1–6.
# It is self-contained; earlier cells do not need to expose variables.
# Results are simulation-only unless an explicitly supplied, labeled clinical CSV is used.

import os, sys, json, time, zipfile, shutil, warnings, subprocess, importlib.util
from pathlib import Path
for module, package in [('xgboost','xgboost'), ('imblearn','imbalanced-learn'), ('joblib','joblib')]:
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', package])
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
                             confusion_matrix, brier_score_loss, roc_curve)
from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import binomtest

CKD7_SEED = 20261127
CKD7_FAST = bool(int(os.environ.get('CKD7_FAST', '0')))  # 1 for a quick smoke test, NEVER for manuscript numbers
CKD7_REAL_CSV = os.environ.get('CKD7_REAL_CSV', '')  # optional, explicit compatible labeled clinical CSV
CKD7_ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('/mnt/data')
CKD7_OUT = CKD7_ROOT / 'CKD_Stage7_Ablation_Validation'
if CKD7_OUT.exists(): shutil.rmtree(CKD7_OUT)
CKD7_OUT.mkdir(parents=True, exist_ok=True)


def run_ckd_stage7():
    started = time.time()
    n_train_source = 4000 if CKD7_FAST else 100000
    n_cohort = 1500 if CKD7_FAST else 20000
    n_trees = 55 if CKD7_FAST else 400
    paper_trees = 65 if CKD7_FAST else 500
    lab_columns = ['Serum_Creatinine','BUN','eGFR','Systolic_BP',
                   'Diastolic_BP','Hemoglobin','Albumin']
    raw_cols = ['Age','Gender','Serum_Creatinine','BUN','eGFR',
                'Systolic_BP','Diastolic_BP','Hemoglobin','Albumin',
                'Diabetes','Hypertension']
    rates = (0.00, 0.10, 0.20, 0.30)

    def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))

    # Exact Stage-6 fallback generator, reused to keep the benchmark consistent.
    # Synthetic labels are generated first; biomarker measurements depend on CKD status.
    # These data ARE NOT independently diagnosed patient records.
    def stage6_simulator(n, seed, noise=1.0):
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

    # Optional real data deliberately requires explicit opt-in. Do not silently treat
    # a prior synthetic CKD CSV in Kaggle Inputs as real patient data.
    if CKD7_REAL_CSV:
        p = Path(CKD7_REAL_CSV)
        if not p.is_file(): raise FileNotFoundError(f'CKD7_REAL_CSV not found: {p}')
        all_data = pd.read_csv(p, low_memory=False)
        all_data.columns = all_data.columns.astype(str).str.strip()
        if not set(raw_cols + ['CKD']).issubset(all_data.columns):
            raise ValueError('Real CKD CSV must provide CKD plus these Stage-6-compatible columns: '
                             + ', '.join(raw_cols))
        yraw = all_data['CKD'].astype(str).str.strip().str.lower().str.replace(r'\s+','',regex=True)
        ymapped = yraw.map({'1':1,'0':0,'ckd':1,'notckd':0,'nonckd':0,
                            'true':1,'false':0,'positive':1,'negative':0})
        all_data = all_data.loc[ymapped.notna(),raw_cols+['CKD']].copy().reset_index(drop=True)
        all_data['CKD'] = ymapped.dropna().astype('int8').to_numpy()
        if len(all_data) < 250 or all_data['CKD'].nunique() != 2:
            raise ValueError('Insufficient labeled records or missing a CKD class.')
        for c in raw_cols:
            if c != 'Gender': all_data[c] = pd.to_numeric(all_data[c], errors='coerce')
        if len(all_data) < 600:
            print('CAUTION: Real dataset is small; estimates will have substantial uncertainty.')
        mode = 'user_supplied_labeled_csv_label_provenance_not_verified'
        source_description = str(p)
    else:
        prior = CKD7_ROOT/'CKD_Independent_Benchmark'/'synthetic_ckd_new_generator.csv'
        if prior.is_file() and not CKD7_FAST:
            check = pd.read_csv(prior)
            if len(check)==n_train_source and set(raw_cols+['CKD']).issubset(check.columns):
                all_data = check[raw_cols+['CKD']].copy()
                mode = 'stage6_compatible_existing_synthetic_benchmark'
                source_description = str(prior)
            else:
                all_data = stage6_simulator(n_train_source, CKD7_SEED)
                mode = 'new_simulated_study'
                source_description = f'original Stage-6 generator, seed {CKD7_SEED}'
        else:
            all_data = stage6_simulator(n_train_source, CKD7_SEED)
            mode = 'new_simulated_study'
            source_description = f'original Stage-6 generator, seed {CKD7_SEED}'
    is_synthetic = not bool(CKD7_REAL_CSV)
    all_data = all_data.reset_index(drop=True)
    y = all_data['CKD'].astype('int8').to_numpy()
    print('\nSTAGE 7 |',mode,'| records:',len(all_data),'| CKD fraction:',round(y.mean(),4),flush=True)
    print('Use real-data claims ONLY when independently validated clinical records are provided.', flush=True)

    ix = np.arange(len(all_data))
    if is_synthetic:
        development, ignored = train_test_split(ix,test_size=.20,
            stratify=y,random_state=CKD7_SEED)
        train_idx,val_idx = train_test_split(development,test_size=.20,
            stratify=y[development],random_state=CKD7_SEED+1)
        test_idx = None  # Previously inspected benchmark test records are excluded.
    else:
        development,test_idx = train_test_split(ix,test_size=.20,
            stratify=y,random_state=CKD7_SEED+704)
        train_idx,val_idx = train_test_split(development,test_size=.20,
            stratify=y[development],random_state=CKD7_SEED+705)
    train_raw = all_data.loc[train_idx,raw_cols].reset_index(drop=True)
    val_raw = all_data.loc[val_idx,raw_cols].reset_index(drop=True)
    y_train,y_val = y[train_idx],y[val_idx]
    print('Train:',len(train_idx),'Validation:',len(val_idx),
          '| Test: fresh independent synthetic cohorts' if is_synthetic else f'| Untouched test: {len(test_idx)}')

    def normalize_raw(frame):
        z=frame[raw_cols].copy().reset_index(drop=True)
        genders=z['Gender'].astype(str).str.strip().str.lower().map({
            'm':1.,'male':1.,'1':1.,'f':0.,'female':0.,'0':0.,'nan':np.nan})
        z['Gender']=genders
        return z.apply(pd.to_numeric,errors='coerce').astype('float32')

    train_raw = normalize_raw(train_raw)
    val_raw = normalize_raw(val_raw)

    def mask_raw(data, rate, seed):
        out = data.copy()
        if rate <= 0: return out
        r = np.random.default_rng(seed)
        for c in lab_columns:
            missing = (r.random(len(out)) < rate) & out[c].notna().to_numpy()
            out.loc[missing,c]=np.nan
        return out

    def make_features(raw, kind):
        # Compute derived features only AFTER applying missingness to the raw labs.
        # This prevents engineering from leaking an intentionally hidden measurement.
        x=raw.copy()
        if kind in ('baseline','logistic'):
            x['Creatinine_BUN_Ratio']=x['Serum_Creatinine']/x['BUN'].clip(lower=1e-5)
            x['BP_Product']=x['Systolic_BP']*x['Diastolic_BP']/1000.
        if kind == 'logistic':
            x['Pulse_Pressure']=x['Systolic_BP']-x['Diastolic_BP']
            x['Mean_Arterial_Pressure']=(x['Systolic_BP']+2*x['Diastolic_BP'])/3.
            x['BUN_to_eGFR']=x['BUN']/x['eGFR'].clip(lower=1.)
            x['Creatinine_to_eGFR']=x['Serum_Creatinine']/x['eGFR'].clip(lower=1.)
            x['eGFR_by_Age']=x['eGFR']/x['Age'].clip(lower=18.)
            x['Anemia_Renal_Interaction']=x['Hemoglobin']*x['eGFR']/100.
            x['Diabetes_Hypertension']=x['Diabetes']*x['Hypertension']
            x['Creatinine_BUN_Interaction']=x['Serum_Creatinine']*x['BUN']
        if kind == 'robust':
            x['Pulse_Pressure']=x['Systolic_BP']-x['Diastolic_BP']
            x['Mean_Arterial_Pressure']=(x['Systolic_BP']+2*x['Diastolic_BP'])/3.
        return x.astype('float32')

    X_base=make_features(train_raw,'baseline')
    X_lr=make_features(train_raw,'logistic')
    X_rob=make_features(train_raw,'robust')
    monotone={'Serum_Creatinine':1,'BUN':1,'eGFR':-1}
    device='cpu'
    if not CKD7_FAST:
        try:
            t=subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True)
            if t.returncode==0:
                probe=xgb.XGBClassifier(n_estimators=2,tree_method='hist',device='cuda')
                probe.fit(np.arange(40,dtype='float32').reshape(20,2),
                          np.r_[np.zeros(10),np.ones(10)])
                cfg=json.loads(probe.get_booster().save_config())
                if str(cfg['learner']['generic_param']['device']).startswith('cuda'):
                    device='cuda'
        except Exception as exc: print('GPU test failed:',str(exc)[:150])
    print('XGBoost device:',device,flush=True)

    def xgb_model(constrained=False,seed=0,n_estimators=n_trees):
        return xgb.XGBClassifier(n_estimators=n_estimators,max_depth=4,
            learning_rate=.045,subsample=.88,colsample_bytree=.88,
            min_child_weight=4,reg_lambda=6.0,reg_alpha=.18,
            objective='binary:logistic',eval_metric='logloss',
            monotone_constraints=(monotone if constrained else None),
            tree_method='hist',device=device,random_state=seed,n_jobs=2)

    models={}
    paper_config=dict(n_estimators=paper_trees,max_depth=6,learning_rate=.05,
        subsample=.8,colsample_bytree=.75,min_child_weight=3,
        scale_pos_weight=1.25,objective='binary:logistic',eval_metric='logloss',
        tree_method='hist',device=device,random_state=CKD7_SEED,n_jobs=2)
    models['A_XGB_ADASYN']=ImbPipeline([
        ('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
        ('scale',StandardScaler()),
        ('adasyn',ADASYN(random_state=CKD7_SEED,n_neighbors=5)),
        ('model',xgb.XGBClassifier(**paper_config))])
    print('Fitting A: manuscript-style XGBoost + ADASYN...',flush=True)
    baseline_flag='ADASYN applied'
    try:
        models['A_XGB_ADASYN'].fit(X_base,y_train)
    except ValueError as exc:
        # Avoid presenting a no-ADASYN fallback as a successful ADASYN baseline.
        raise RuntimeError('ADASYN baseline failed. Fix data balance/feature quality before comparison: '+str(exc))

    print('Fitting B: regularized Logistic Regression...',flush=True)
    models['B_Logistic_Regression']=Pipeline([
        ('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
        ('scale',StandardScaler()),
        ('model',LogisticRegression(C=.3,max_iter=1700,random_state=CKD7_SEED))])
    models['B_Logistic_Regression'].fit(X_lr,y_train)

    augmented_raw=pd.concat([
        train_raw,
        mask_raw(train_raw,.08,CKD7_SEED+201),
        mask_raw(train_raw,.18,CKD7_SEED+301)
    ],ignore_index=True)
    X_aug=make_features(augmented_raw,'robust')
    y_aug=np.tile(y_train,3)

    # C vs D isolates monotonic constraints; E vs F isolates constraints with
    # identical augmented training records; C vs E isolates augmentation.
    specs=[('C_Regularized_XGB',False,False),
           ('D_Constrained_XGB',True,False),
           ('E_Augmented_XGB',False,True),
           ('F_Constrained_Augmented_XGB',True,True)]
    for name,constrained,augmented in specs:
        print('Fitting',name,'| constrained:',constrained,
              '| training missingness:',augmented,flush=True)
        m=xgb_model(constrained=constrained,seed=CKD7_SEED+400)
        m.fit(X_aug if augmented else X_rob,y_aug if augmented else y_train)
        models[name]=m

    # G isolates the gain from bagging relative to F; H isolates the blend with LR.
    bags=[models['F_Constrained_Augmented_XGB']]
    for j in [1,2]:
        extra=pd.concat([
            train_raw,mask_raw(train_raw,.08,CKD7_SEED+201+j*100),
            mask_raw(train_raw,.18,CKD7_SEED+301+j*100)
        ],ignore_index=True)
        m=xgb_model(constrained=True,seed=CKD7_SEED+400+j)
        print('Fitting additional constrained augmented bag',j,'of 2...',flush=True)
        m.fit(make_features(extra,'robust'),y_aug)
        bags.append(m)
    names=['A_XGB_ADASYN','B_Logistic_Regression','C_Regularized_XGB',
           'D_Constrained_XGB','E_Augmented_XGB',
           'F_Constrained_Augmented_XGB','G_Constrained_Ensemble',
           'H_Full_Stage6_Blend']

    def probabilities(name, raw):
        if name=='A_XGB_ADASYN':
            return models[name].predict_proba(make_features(raw,'baseline'))[:,1]
        if name=='B_Logistic_Regression':
            return models[name].predict_proba(make_features(raw,'logistic'))[:,1]
        features=make_features(raw,'robust')
        if name in models:
            return models[name].predict_proba(features)[:,1]
        shared=np.mean([m.predict_proba(features)[:,1] for m in bags],axis=0)
        if name=='G_Constrained_Ensemble': return shared
        if name=='H_Full_Stage6_Blend':
            return .65*shared+.35*models['B_Logistic_Regression'].predict_proba(
                make_features(raw,'logistic'))[:,1]
        raise KeyError(name)

    def threshold_on_validation(ytrue,p):
        grid=np.arange(.30,.701,.01)
        scores=np.array([((p>=t)==ytrue).mean() for t in grid])
        best=np.flatnonzero(scores>=scores.max()-1e-12)
        return float(grid[best[np.argmin(np.abs(grid[best]-.50))]])

    def get_metrics(ytrue,p,t):
        predicted=(p>=t).astype('int8')
        tn,fp,fn,tp=confusion_matrix(ytrue,predicted,labels=[0,1]).ravel()
        return dict(accuracy=float(accuracy_score(ytrue,predicted)),
            roc_auc=float(roc_auc_score(ytrue,p)),
            CKD_F1=float(f1_score(ytrue,predicted,zero_division=0)),
            sensitivity=float(tp/(tp+fn)) if tp+fn else float('nan'),
            specificity=float(tn/(tn+fp)) if tn+fp else float('nan'),
            CKD_precision=float(precision_score(ytrue,predicted,zero_division=0)),
            brier=float(brier_score_loss(ytrue,p)),
            TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))

    # Pre-test threshold selection on clean development-validation records ONLY.
    val_p={name:probabilities(name,val_raw) for name in names}
    cutoffs={name:threshold_on_validation(y_val,val_p[name]) for name in names}
    validation=[]
    for name in names:
        val_metrics=get_metrics(y_val,val_p[name],cutoffs[name])
        validation.append(dict(model=name,threshold=cutoffs[name],**val_metrics))
    pd.DataFrame(validation).to_csv(CKD7_OUT/'validation_thresholds_and_metrics.csv',index=False)
    (CKD7_OUT/'frozen_model_thresholds.json').write_text(json.dumps(cutoffs,indent=2))
    print('\nValidation-only cutoffs:',cutoffs,'\n',flush=True)

    # New cohorts 1601/1602/1603 were not used in Stages 1–6.
    if is_synthetic:
        cohorts=[(f'new_seed_{s}',stage6_simulator(n_cohort,CKD7_SEED+s,
                           noise=(1.30 if s==1603 else 1.0)))
                 for s in [1601,1602,1603]]
    else:
        cohorts=[('untouched_real_test',all_data.iloc[test_idx].reset_index(drop=True))]

    evaluated=[]
    pairs=[]
    selected_predictions=[]
    selective=[]
    # Freeze the disagreement cutoff on clean validation data (80th percentile).
    val_bag_matrix=np.column_stack([m.predict_proba(make_features(val_raw,'robust'))[:,1]
                                    for m in bags])
    disagreement_cutoff=float(np.quantile(val_bag_matrix.std(axis=1),.80))
    for ci,(cohort_name,cohort) in enumerate(cohorts):
        yy=cohort['CKD'].to_numpy('int8')
        raw=normalize_raw(cohort[raw_cols])
        for missing_rate in rates:
            # A SHARED MASK is created once for every model, guaranteeing paired tests.
            seed=CKD7_SEED+16000+ci*1000+int(missing_rate*100)
            masked=mask_raw(raw,missing_rate,seed)
            prob={name:probabilities(name,masked) for name in names}
            correctness={}
            for name in names:
                met=get_metrics(yy,prob[name],cutoffs[name])
                evaluated.append(dict(cohort=cohort_name,missing_rate=missing_rate,
                                      model=name,threshold=cutoffs[name],**met))
                correctness[name]=((prob[name]>=cutoffs[name])==yy)
            if ci==0:
                for n in ['A_XGB_ADASYN','B_Logistic_Regression','H_Full_Stage6_Blend']:
                    selected_predictions.append(pd.DataFrame({
                        'cohort':cohort_name,'missing_rate':missing_rate,
                        'row':np.arange(len(yy)),'truth':yy,'model':n,
                        'probability':prob[n],
                        'prediction':(prob[n]>=cutoffs[n]).astype('int8')}))
            # Predeclared primary comparisons: full H vs A & B, for all levels,
            # on two new independent-seed cohorts; shifted cohort is exploratory.
            for comparator in ['A_XGB_ADASYN','B_Logistic_Regression']:
                a=correctness['H_Full_Stage6_Blend']
                b=correctness[comparator]
                a_only=int(np.sum(a&~b)); b_only=int(np.sum(~a&b))
                difference=a.astype('int8')-b.astype('int8')
                # A paired nonparametric bootstrap is equivalent to multinomial
                # resampling of the {-1,0,+1} paired-difference categories.
                counts=np.array([(difference==-1).sum(),(difference==0).sum(),
                                 (difference==1).sum()])
                rng=np.random.default_rng(CKD7_SEED+19000+ci*1000+
                    int(missing_rate*100)*7+(0 if comparator=='A_XGB_ADASYN' else 1))
                resampled=rng.multinomial(len(yy),counts/len(yy),size=(300 if CKD7_FAST else 2400))
                bootstrap=(resampled[:,2]-resampled[:,0])/len(yy)
                low,high=np.quantile(bootstrap,[.025,.975])
                pval=(float(binomtest(min(a_only,b_only),a_only+b_only,.5).pvalue)
                      if (a_only+b_only)>0 else 1.0)
                # if both are perfectly identical, exact p = 1
                # (scipy.binomtest handles n=0 only on some releases)
                pairs.append(dict(cohort=cohort_name,missing_rate=missing_rate,
                    model='H_Full_Stage6_Blend',against=comparator,
                    accuracy_difference=float(difference.mean()),
                    ci95_lower=float(low),ci95_upper=float(high),
                    full_only_correct=a_only,comparator_only_correct=b_only,
                    mcnemar_exact_p=pval,
                    family=('primary_16_tests' if is_synthetic and ci<2 else
                            'primary_8_tests' if not is_synthetic else 'shift_exploratory')))
            bag_preds=np.column_stack([m.predict_proba(make_features(masked,'robust'))[:,1]
                                        for m in bags])
            retained=(bag_preds.std(axis=1)<=disagreement_cutoff)
            selective.append(dict(cohort=cohort_name,missing_rate=missing_rate,
                cutoff_from_clean_validation=disagreement_cutoff,
                retained_fraction=float(retained.mean()),
                accuracy_retained=float(correctness['G_Constrained_Ensemble'][retained].mean())
                    if retained.sum() else None,
                accuracy_all=float(correctness['G_Constrained_Ensemble'].mean())))
        print('Evaluated',cohort_name,'under 0/10/20/30% missingness',flush=True)

    results=pd.DataFrame(evaluated)
    results.to_csv(CKD7_OUT/'all_models_all_cohorts.csv',index=False)
    pd.concat(selected_predictions,ignore_index=True).to_csv(
        CKD7_OUT/'first_cohort_paired_predictions.csv',index=False)
    paired=pd.DataFrame(pairs)
    paired['mcnemar_p_holm_primary']=np.nan
    primary_ix=paired.index[paired.family.str.startswith('primary_')].tolist()
    if primary_ix:
        ordered=sorted(primary_ix,key=lambda i:paired.at[i,'mcnemar_exact_p'])
        running=0.
        for rank,i in enumerate(ordered):
            running=max(running,(len(ordered)-rank)*float(paired.at[i,'mcnemar_exact_p']))
            paired.at[i,'mcnemar_p_holm_primary']=min(1.,running)
    paired.to_csv(CKD7_OUT/'paired_accuracy_CI_McNemar_Holm.csv',index=False)
    pd.DataFrame(selective).to_csv(CKD7_OUT/'selective_disagreement_diagnostic.csv',index=False)

    # Useful controlled comparisons isolating which component improves performance.
    contrasts=[('constraints_without_augmentation','D_Constrained_XGB','C_Regularized_XGB'),
               ('augmentation_without_constraints','E_Augmented_XGB','C_Regularized_XGB'),
               ('constraints_with_augmentation','F_Constrained_Augmented_XGB','E_Augmented_XGB'),
               ('augmentation_with_constraints','F_Constrained_Augmented_XGB','D_Constrained_XGB'),
               ('ensemble_effect','G_Constrained_Ensemble','F_Constrained_Augmented_XGB'),
               ('logistic_blend_effect','H_Full_Stage6_Blend','G_Constrained_Ensemble'),
               ('full_vs_baseline','H_Full_Stage6_Blend','A_XGB_ADASYN'),
               ('full_vs_strong_logistic','H_Full_Stage6_Blend','B_Logistic_Regression')]
    full_clean=results[(results.missing_rate==0)&(results.cohort!='new_seed_1603')]
    mean_acc=results.groupby(['model','missing_rate']).accuracy.mean().unstack()
    report=[]
    for concept,treated,control in contrasts:
        for mr in rates:
            for cohort in results.cohort.unique():
                a=results[(results.model==treated)&(results.missing_rate==mr)&(results.cohort==cohort)].accuracy.iloc[0]
                b=results[(results.model==control)&(results.missing_rate==mr)&(results.cohort==cohort)].accuracy.iloc[0]
                report.append(dict(component=concept,cohort=cohort,
                        missing_rate=mr,treated_model=treated,control_model=control,
                        accuracy_gain_pp=100*(a-b)))
    pd.DataFrame(report).to_csv(CKD7_OUT/'component_ablation_accuracy_differences.csv',index=False)
    mean_acc.to_csv(CKD7_OUT/'mean_accuracy_by_missingness.csv')

    fig,ax=plt.subplots(figsize=(10,6))
    for name in names:
        ax.plot(np.array(rates)*100,mean_acc.loc[name].to_numpy()*100,
                marker='o',label=name)
    ax.set_title('Stage 7: controlled CKD missing-lab ablations')
    ax.set_xlabel('Randomly masked lab values (%)');ax.set_ylabel('Mean accuracy (%)')
    ax.legend(fontsize=7,loc='best');fig.tight_layout()
    fig.savefig(CKD7_OUT/'accuracy_vs_missingness.png',dpi=180);plt.close(fig)
    if is_synthetic:
        cdf=cohorts[0][1]; yl=cdf.CKD.to_numpy('int8')
    else:
        cdf=cohorts[0][1]; yl=cdf.CKD.to_numpy('int8')
    initial=normalize_raw(cdf[raw_cols])
    stressed=mask_raw(initial,.20,CKD7_SEED+16000+0*1000+20)
    fig,ax=plt.subplots(figsize=(7.5,6))
    for name in ['A_XGB_ADASYN','B_Logistic_Regression','F_Constrained_Augmented_XGB',
                 'G_Constrained_Ensemble','H_Full_Stage6_Blend']:
        pp=probabilities(name,stressed)
        fpr,tpr,_=roc_curve(yl,pp)
        ax.plot(fpr,tpr,label=f'{name}: {roc_auc_score(yl,pp):.4f}')
    ax.plot([0,1],[0,1],linestyle='--',color='grey')
    ax.set_xlabel('False-positive rate');ax.set_ylabel('True-positive rate')
    ax.set_title('Cohort 1 ROC with 20% missing labs');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(CKD7_OUT/'ROC_20pct_missing.png',dpi=180);plt.close(fig)

    # TreeSHAP for the constrained augmented XGB component, not a claim
    # that these values explain the Logistic Regression part of the blend.
    try:
        xx=make_features(stressed.iloc[:min(600,len(stressed))],'robust')
        shap_vals=bags[0].get_booster().predict(xgb.DMatrix(xx),pred_contribs=True)
        imp=pd.DataFrame({'feature':xx.columns,
            'mean_abs_TreeSHAP_raw_margin':np.abs(shap_vals[:,:-1]).mean(axis=0)})
        imp=imp.sort_values('mean_abs_TreeSHAP_raw_margin',ascending=False)
        imp.to_csv(CKD7_OUT/'constrained_XGB_component_SHAP.csv',index=False)
        sub=imp.head(15).iloc[::-1]
        fig,ax=plt.subplots(figsize=(8,5))
        ax.barh(sub.feature,sub.mean_abs_TreeSHAP_raw_margin)
        ax.set_xlabel('Mean |TreeSHAP|, XGBoost component (raw margin)')
        fig.tight_layout();fig.savefig(CKD7_OUT/'constrained_XGB_component_SHAP.png',dpi=180)
        plt.close(fig)
    except Exception as err: print('SHAP component unavailable:',str(err)[:180])

    # Save all fitted models, plus feature lists and frozen classification cutoffs.
    joblib.dump({'models':models,'bags':bags,'thresholds':cutoffs,
                 'feature_columns':{'baseline':list(X_base.columns),
                                    'logistic':list(X_lr.columns),
                                    'robust':list(X_rob.columns)},
                 'monotone_constraints':monotone},
                CKD7_OUT/'all_stage7_models.joblib',compress=3)
    all_data.to_csv(CKD7_OUT/'source_dataset.csv',index=False)
    manifest={'experiment':'Stage 7 controlled ablation with paired robustness tests',
        'mode':mode,'source':source_description,'synthetic':is_synthetic,
        'train_records':len(train_idx),'validation_records':len(val_idx),
        'test_records':len(test_idx) if test_idx is not None else None,
        'cohort_records':n_cohort if is_synthetic else None,
        'model_names':names,'cohort_seeds':([CKD7_SEED+s for s in (1601,1602,1603)] if is_synthetic else []),
        'label_policy':'Synthetic outcome-first labels: simulation, not clinical diagnosis',
        'masking':'Same missing-value mask for all models on each cohort/condition; derived variables computed after masking',
        'thresholds':'Per-model thresholds selected on CLEAN development validation accuracy; frozen for all held-out cohorts and mask levels',
        'primary_family':'H vs A/B, 0/10/20/30% missingness on cohorts 1601 and 1602 (16 Holm-adjusted tests)' if is_synthetic else
                         'H vs A/B across 0/10/20/30% missingness on untouched real test (8 Holm-adjusted tests)',
        'high_noise_cohort':'Exploratory, not part of primary multiple-testing family',
        'method_NaN_augmentation_rates':[.08,.18],
        'missing_test_rates':list(rates),'lab_columns_masked':lab_columns,
        'xgb_device':device,'ADASYN_status':baseline_flag,
        'models':{'C':'unconstrained, clean','D':'constrained, clean',
                  'E':'unconstrained, missingness-augmented',
                  'F':'constrained, missingness-augmented',
                  'G':'three-bag constrained augmented ensemble',
                  'H':'0.65*G+0.35*regularized_LR'},
        'notes':['A/B have different feature sets, reflecting the preexisting controls',
                 'C/D/E/F share the same raw/engineered features and XGBoost hyperparameters',
                 'The simulation design is not intended to validate clinical CKD prediction',
                 'Do not claim the best model on test data was prospectively selected',
                 'SHAP describes a single XGBoost component, not the entire blend'],
        'seconds':round(time.time()-started,1)}
    (CKD7_OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (CKD7_OUT/'README.txt').write_text(
        'Stage 7 compares eight CKD ablation models (including an ensemble-only control) '
        'on identical data and aligned missingness masks at 0, 10, 20 and 30 percent. '
        'Per-model thresholds are selected using development validation accuracy before independent-cohort testing. '
        'Paired bootstrap confidence intervals and exact McNemar p values compare the fixed full framework with '
        'XGBoost+ADASYN and regularized logistic regression; Holm adjustment covers the predefined primary test family. '
        'Results on simulated labels do not provide independent clinical evidence. '
        'Only a compatible explicitly specified labeled clinical CSV activates real-dataset mode.\n')

    # Recover the full executed source from notebook history for reproducibility.
    # A Python-file execution can copy its own source instead.
    try:
        history=get_ipython().history_manager.input_hist_raw
        matches=[v for v in history if '# CKD STAGE 7' in v and 'def run_ckd_stage7' in v]
        if matches:
            source=max(matches,key=len)
            (CKD7_OUT/'Stage7_Complete_Source.py').write_text(source,encoding='utf-8')
            nb={'cells':[{'cell_type':'code','execution_count':None,'metadata':{},
                          'outputs':[],'source':source.splitlines(keepends=True)}],
                'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
                'nbformat':4,'nbformat_minor':5}
            (CKD7_OUT/'Stage7_Complete_Source.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf-8')
    except Exception as exc: print('Notebook-source capture issue:',str(exc)[:100])
    if not (CKD7_OUT/'Stage7_Complete_Source.py').exists() and '__file__' in globals():
        (CKD7_OUT/'Stage7_Complete_Source.py').write_text(Path(__file__).read_text(),encoding='utf-8')

    output_zip=CKD7_ROOT/'CKD_Stage7_Ablation_Validation.zip'
    with zipfile.ZipFile(output_zip,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in CKD7_OUT.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(CKD7_ROOT))
    print('\nSTAGE 7 RESULTS — mean accuracy by missingness:\n',
          (100*mean_acc).round(3).to_string())
    print('\nPREDECLARED PAIRED COMPARISONS (first 12 rows):\n',
          paired[['cohort','missing_rate','against','accuracy_difference',
                  'ci95_lower','ci95_upper','mcnemar_exact_p',
                  'mcnemar_p_holm_primary']].head(12).to_string(index=False))
    print('\nOUTPUT:',output_zip,'| ZIP size MB:',round(output_zip.stat().st_size/2**20,2))
    try:
        from IPython.display import display,FileLink
        display(FileLink(str(output_zip)))
    except Exception: pass
    return manifest

CKD_STAGE7_SUMMARY=run_ckd_stage7()