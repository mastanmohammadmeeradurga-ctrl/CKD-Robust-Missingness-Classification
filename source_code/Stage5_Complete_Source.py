# CKD STAGE 5 -- SINGLE KAGGLE CELL: honest accuracy-focused model improvement
# Run this AFTER Cells 1-4. It also works if the independent benchmark was run
# separately: the SAME synthetic generator/seed will reconstruct its data.
# This is synthetic-data research, not diagnostic validation on real patients.

import sys, subprocess, importlib.util, json, zipfile, warnings, time
from pathlib import Path
for _module, _package in [('imblearn','imbalanced-learn'),('xgboost','xgboost'),
                          ('lightgbm','lightgbm'),('catboost','catboost'),('joblib','joblib')]:
    if importlib.util.find_spec(_module) is None:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', _package])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, xgboost as xgb
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
                             confusion_matrix, roc_curve, log_loss, brier_score_loss)
from scipy.stats import binomtest


def run_ckd_stage5():
    SEED = 20261127    # SAME seed as the preceding independent-benchmark experiment
    FAST = bool(int(__import__('os').environ.get('CKD_STAGE5_FAST', '0')))  # for a brief local test only
    N = 5000 if FAST else 100000
    N_EXTERNAL = 1500 if FAST else 20000
    FOLDS = 2 if FAST else 5
    ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('/mnt/data')
    OUT5 = ROOT / 'CKD_Stage5_Independent_Stacking'
    OUT5.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    RAW = ['Age','Gender','Serum_Creatinine','BUN','eGFR','Systolic_BP',
           'Diastolic_BP','Hemoglobin','Albumin','Diabetes','Hypertension']
    BASE_EXTRA = ['Creatinine_BUN_Ratio', 'BP_Product']

    def s5_sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -35, 35)))

    def s5_generate(n, seed, noise=1.0):
        # EXACT generator of the previous Independent Benchmark (not the old Stage 1 generator).
        r = np.random.default_rng(seed)
        age = np.clip(np.rint(r.normal(54,16,n)),18,90).astype(int)
        male = r.binomial(1,.49,n)
        diab = r.binomial(1,s5_sigmoid(-1.15+.027*(age-50)),n)
        htn = r.binomial(1,s5_sigmoid(-.4+.033*(age-50)+.55*diab),n)
        latent = r.normal(0,1,n)
        p = s5_sigmoid(-.65+.018*(age-50)+.8*diab+.55*htn+.34*latent)
        ckd = r.binomial(1,p,n).astype(int)
        egfr = np.clip(99-(24+5*diab)*ckd-.22*(age-50)-4*diab+r.normal(0,16*noise,n),8,150)
        cr = np.clip(.85+.50*ckd+.16*ckd*diab+.008*(age-50)+.10*male+
                     r.normal(0,.27*noise,n),.3,6)
        bun = np.clip(14+12*ckd+2.4*diab+r.normal(0,9*noise,n),3,95)
        sbp = np.clip(118+.35*(age-50)+15*htn+4*ckd*htn+
                      r.normal(0,14*noise,n),80,220)
        dbp = np.clip(77+.12*(age-50)+9*htn+r.normal(0,9*noise,n),45,135)
        hb = np.clip(14.2+.65*male-1.1*ckd-.3*diab+
                     r.normal(0,1.25*noise,n),6,20)
        albumin = np.clip(4.15-.32*ckd-.1*diab+
                          r.normal(0,.40*noise,n),1.5,5.8)
        return pd.DataFrame({'Age':age,'Gender':np.where(male==1,'M','F'),
            'Serum_Creatinine':cr,'BUN':bun,'eGFR':egfr,'Systolic_BP':sbp,
            'Diastolic_BP':dbp,'Hemoglobin':hb,'Albumin':albumin,
            'Diabetes':diab,'Hypertension':htn,'CKD':ckd})

    def s5_features(frame, extended):
        z = frame[RAW].copy()
        z['Gender'] = z['Gender'].map({'F':0,'M':1,'f':0,'m':1}).fillna(z['Gender']).astype(float)
        z = z.astype('float32')
        z['Creatinine_BUN_Ratio'] = z['Serum_Creatinine'] / z['BUN'].clip(lower=1e-5)
        z['BP_Product'] = z['Systolic_BP'] * z['Diastolic_BP'] / 1000.
        if extended:
            # All features derive ONLY from observed input columns, never the target.
            z['Pulse_Pressure'] = z['Systolic_BP'] - z['Diastolic_BP']
            z['Mean_Arterial_Pressure'] = (z['Systolic_BP']+2*z['Diastolic_BP'])/3.
            z['BUN_to_eGFR'] = z['BUN'] / z['eGFR'].clip(lower=1.)
            z['Creatinine_to_eGFR'] = z['Serum_Creatinine'] / z['eGFR'].clip(lower=1.)
            z['eGFR_by_Age'] = z['eGFR'] / z['Age'].clip(lower=18.)
            z['Anemia_Renal_Interaction'] = z['Hemoglobin']*z['eGFR']/100.
            z['Diabetes_Hypertension'] = z['Diabetes']*z['Hypertension']
            z['Creatinine_BUN_Interaction'] = z['Serum_Creatinine']*z['BUN']
        return z.astype('float32')

    def s5_metrics(y, proba, threshold):
        prob = np.asarray(proba).reshape(-1)
        pred = (prob >= threshold).astype('int8')
        tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
        return {'accuracy':float(accuracy_score(y,pred)),
                'roc_auc':float(roc_auc_score(y,prob)),
                'ckd_f1':float(f1_score(y,pred,zero_division=0)),
                'precision':float(precision_score(y,pred,zero_division=0)),
                'sensitivity':float(tp/(tp+fn)),
                'specificity':float(tn/(tn+fp)),
                'brier':float(brier_score_loss(y,prob)),
                'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}

    def s5_threshold(y, p):
        # Optimize accuracy on VALIDATION ONLY. Tie break favors 0.5.
        candidates = np.round(np.arange(.30,.701,.005),4)
        accuracies = np.array([np.mean((p >= t) == np.asarray(y)) for t in candidates])
        choices = np.flatnonzero(accuracies >= max(accuracies)-1e-12)
        return float(candidates[choices[np.argmin(abs(candidates[choices]-.5))]])

    # --------- GPU selection, graceful CPU fallback if Kaggle GPU is unavailable ---------
    device = 'cpu'
    if not FAST:
        try:
            smi = subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True)
            if smi.returncode==0:
                toy = xgb.XGBClassifier(n_estimators=2,device='cuda',tree_method='hist')
                toy.fit(np.arange(40,dtype='float32').reshape(20,2),
                        np.r_[np.zeros(10),np.ones(10)])
                configured=json.loads(toy.get_booster().save_config())['learner']['generic_param']['device']
                if str(configured).startswith('cuda'):
                    device = 'cuda'
        except Exception as error:
            print('GPU check failed; using CPU:',str(error)[:130])
    print('Stage 5 XGBoost device:',device,flush=True)

    # --------- Match preceding benchmark exactly, or reconstruct it ---------
    reference_csv = ROOT/'CKD_Independent_Benchmark'/'synthetic_ckd_new_generator.csv'
    if reference_csv.exists() and not FAST:
        previous = pd.read_csv(reference_csv)
        if len(previous)==N and set(RAW+['CKD']).issubset(previous.columns):
            raw_df = previous
            origin = 'Existing CKD_Independent_Benchmark dataset'
        else:
            raw_df = s5_generate(N,SEED)
            origin = 'Reconstructed from benchmark generator: existing CSV had different size/schema'
    else:
        raw_df = s5_generate(N,SEED)
        origin = 'Reconstructed from same independent-benchmark generator and seed'
    print('Dataset:',origin,'| N:',len(raw_df),flush=True)
    y = raw_df['CKD'].astype('int8')
    base = s5_features(raw_df,extended=False)
    expanded = s5_features(raw_df,extended=True)
    all_indices = np.arange(len(raw_df))
    i_dev,_unused_test = train_test_split(all_indices,test_size=.20,stratify=y,random_state=SEED)
    i_tr,i_val = train_test_split(i_dev,test_size=.20,stratify=y.iloc[i_dev],random_state=SEED+1)
    # The 20% earlier benchmark test is deliberately NOT reused for model selection or final evaluation.
    y_tr = y.iloc[i_tr]
    y_val = y.iloc[i_val]
    B_tr,B_val = base.iloc[i_tr],base.iloc[i_val]
    E_tr,E_val = expanded.iloc[i_tr],expanded.iloc[i_val]
    print('Development train:',len(i_tr),'| validation:',len(i_val),
          '| prior benchmark test excluded:',len(_unused_test),flush=True)

    # --------- Fixed original manuscript-style control (identical input features) ---------
    old_cfg = dict(n_estimators=(65 if FAST else 500),max_depth=6,learning_rate=.05,
                   subsample=.8,colsample_bytree=.75,min_child_weight=3,
                   scale_pos_weight=1.25,objective='binary:logistic',eval_metric='logloss',
                   tree_method='hist',device=device,random_state=SEED,n_jobs=2)
    baseline = ImbPipeline([('scale',StandardScaler()),
                ('adasyn',ADASYN(random_state=SEED,n_neighbors=5)),
                ('model',xgb.XGBClassifier(**old_cfg))])
    print('Training manuscript-style XGBoost + ADASYN control...',flush=True)
    baseline.fit(B_tr,y_tr)
    v_baseline=baseline.predict_proba(B_val)[:,1]
    baseline_threshold=s5_threshold(y_val,v_baseline)

    # --------- Cross-fitted stacking: 5 folds and NO use of the hold-out ---------
    def s5_model(name,fold_seed):
        if name=='Regularized XGBoost':
            return xgb.XGBClassifier(
                n_estimators=(60 if FAST else 500),max_depth=4,learning_rate=.045,
                subsample=.85,colsample_bytree=.85,min_child_weight=4,
                reg_lambda=6,reg_alpha=.15,objective='binary:logistic',
                tree_method='hist',device=device,eval_metric='logloss',
                random_state=fold_seed,n_jobs=2)
        if name=='LightGBM':
            return LGBMClassifier(n_estimators=(70 if FAST else 500),
                num_leaves=15,learning_rate=.04,min_child_samples=45,
                colsample_bytree=.85,subsample=.85,subsample_freq=1,
                reg_lambda=5,reg_alpha=.1,random_state=fold_seed,
                n_jobs=2,verbosity=-1)
        if name=='Logistic Regression':
            return make_pipeline(StandardScaler(),LogisticRegression(
                C=.3,max_iter=1500,random_state=fold_seed))
        if name=='CatBoost':
            return CatBoostClassifier(iterations=(70 if FAST else 550),
                depth=5,learning_rate=.045,l2_leaf_reg=5,loss_function='Logloss',
                random_seed=fold_seed,verbose=False,allow_writing_files=False,
                thread_count=2,task_type='CPU')
        raise KeyError(name)

    stack_members=['Regularized XGBoost','LightGBM','Logistic Regression']
    cv=StratifiedKFold(n_splits=FOLDS,shuffle=True,random_state=SEED+15)
    oof=np.zeros((len(i_tr),len(stack_members)),dtype='float32')
    trained={}
    v_probs={}
    for j,name in enumerate(stack_members):
        print('Cross-fitting:',name,flush=True)
        for fold,(a,b) in enumerate(cv.split(E_tr,y_tr),1):
            mdl=s5_model(name,SEED+100+j*10+fold)
            mdl.fit(E_tr.iloc[a],y_tr.iloc[a])
            oof[b,j]=mdl.predict_proba(E_tr.iloc[b])[:,1]
        final=s5_model(name,SEED+1000+j)
        final.fit(E_tr,y_tr)
        trained[name]=final
        v_probs[name]=final.predict_proba(E_val)[:,1]
    # Cross-fitted OOF predictions train the meta-model; validation is completely held back.
    meta=LogisticRegression(C=.15,max_iter=1000,random_state=SEED+60)
    meta.fit(oof,y_tr)
    val_matrix=np.column_stack([v_probs[n] for n in stack_members])
    v_probs['OOF Logistic Stack']=meta.predict_proba(val_matrix)[:,1]
    v_probs['Equal-Weight Blend']=np.mean(val_matrix,axis=1)
    print('Training independent CatBoost candidate...',flush=True)
    cb=s5_model('CatBoost',SEED+1100)
    cb.fit(E_tr,y_tr)
    trained['CatBoost']=cb
    v_probs['CatBoost']=cb.predict_proba(E_val)[:,1]

    # --------- Select only on validation: include strong baseline as a candidate ---------
    v_probs['Manuscript XGB + ADASYN']=v_baseline
    thresholds={k:s5_threshold(y_val,np.asarray(p)) for k,p in v_probs.items()}
    validation=[]
    for name,p in v_probs.items():
        m=s5_metrics(y_val,p,thresholds[name])
        validation.append({'model':name,'threshold':thresholds[name],**m})
    val_df=pd.DataFrame(validation).sort_values(['accuracy','roc_auc'],ascending=False)
    val_df.to_csv(OUT5/'validation_model_selection.csv',index=False)
    chosen=str(val_df.iloc[0]['model'])
    chosen_t=thresholds[chosen]
    print('\nVALIDATION RANKING:\n',val_df[['model','accuracy','roc_auc','ckd_f1','threshold']].to_string(index=False))
    print('FINAL candidate frozen BEFORE independent cohort:',chosen,'threshold:',chosen_t,flush=True)

    def s5_candidate_proba(name, xb, xe):
        if name=='Manuscript XGB + ADASYN':return baseline.predict_proba(xb)[:,1]
        if name=='OOF Logistic Stack':
            q=np.column_stack([trained[n].predict_proba(xe)[:,1] for n in stack_members])
            return meta.predict_proba(q)[:,1]
        if name=='Equal-Weight Blend':
            return np.mean(np.column_stack([trained[n].predict_proba(xe)[:,1]
                                            for n in stack_members]),axis=1)
        return trained[name].predict_proba(xe)[:,1]

    # --------- Fresh, NEVER-BEFORE-USED generator seeds: final independent evaluation ---------
    new_seeds = [(SEED+500,'new_seed_A',1.0),
                 (SEED+501,'new_seed_B',1.0),
                 (SEED+502,'increased_measurement_noise',1.3)]
    ext_rows=[]; primary_curves=None; differences=[]
    for seed,cohort,noise in new_seeds:
        ext=s5_generate(N_EXTERNAL,seed,noise=noise)
        yy=ext['CKD'].to_numpy('int8')
        bb=s5_features(ext,False)
        ee=s5_features(ext,True)
        candidates=['Manuscript XGB + ADASYN',chosen]
        if chosen=='Manuscript XGB + ADASYN':candidates=['Manuscript XGB + ADASYN']
        results={}
        for name in candidates:
            prob=s5_candidate_proba(name,bb,ee)
            th=thresholds[name]
            met=s5_metrics(yy,prob,th)
            ext_rows.append({'cohort':cohort,'noise':noise,'seed':seed,
                'model':name,'threshold':th,**met})
            results[name]={'prob':prob,'pred':prob>=th,'metrics':met}
        # Also publish a genuinely fixed 0.5-threshold manuscript control.
        control_prob=results['Manuscript XGB + ADASYN']['prob']
        ext_rows.append({'cohort':cohort,'noise':noise,'seed':seed,
            'model':'Manuscript baseline (fixed 0.5)','threshold':.5,
            **s5_metrics(yy,control_prob,.5)})
        if cohort=='new_seed_A':
            primary_curves=(yy,results)
            if chosen!='Manuscript XGB + ADASYN':
                a=results[chosen]['pred']==yy
                b=results['Manuscript XGB + ADASYN']['pred']==yy
                rng=np.random.default_rng(SEED+888)
                bs=[]
                for _ in range(150 if FAST else 1200):
                    ids=rng.integers(0,len(yy),len(yy))
                    bs.append(float(a[ids].mean()-b[ids].mean()))
                ci=np.quantile(bs,[.025,.975])
                n10=int(np.sum(a & ~b)); n01=int(np.sum(~a & b))
                p_value=float(binomtest(min(n10,n01),n10+n01,.5).pvalue) if n10+n01 else 1.
                differences.append({'cohort':cohort,'selected_model':chosen,
                    'accuracy_delta':float(a.mean()-b.mean()),
                    'CI_lower':float(ci[0]),'CI_upper':float(ci[1]),
                    'mcnemar_exact_two_sided_p':p_value,
                    'discordant_selected_correct_baseline_wrong':n10,
                    'discordant_selected_wrong_baseline_correct':n01})
    external=pd.DataFrame(ext_rows)
    external.to_csv(OUT5/'independent_cohort_comparison.csv',index=False)
    print('\nNEW INDEPENDENT COHORT RESULTS:\n',external[
        ['cohort','model','accuracy','roc_auc','ckd_f1','sensitivity','specificity']
    ].to_string(index=False))
    if differences:
        pd.DataFrame(differences).to_csv(OUT5/'paired_significance_new_seed_A.csv',index=False)
        print('\nPaired evidence on fresh seed A:',differences[0])

    # --------- Figures and SHAP for the XGBoost COMPONENT ONLY ---------
    yy,pr=primary_curves
    plt.figure(figsize=(7.5,5.6))
    for name,d in pr.items():
        fpr,tpr,_=roc_curve(yy,d['prob'])
        plt.plot(fpr,tpr,label=f'{name}: AUC {roc_auc_score(yy,d["prob"]):.4f}')
    plt.plot([0,1],[0,1],linestyle='--',color='gray')
    plt.xlabel('False positive rate');plt.ylabel('True positive rate')
    plt.title('Fresh synthetic cohort A: ROC');plt.legend(fontsize=8)
    plt.tight_layout();plt.savefig(OUT5/'independent_ROC.png',dpi=200);plt.close()
    sel=pr[chosen]
    cm=confusion_matrix(yy,sel['pred'],labels=[0,1])
    plt.figure(figsize=(5,4));plt.imshow(cm,cmap='Blues')
    plt.xticks([0,1],['non-CKD','CKD']);plt.yticks([0,1],['non-CKD','CKD'])
    plt.xlabel('Predicted');plt.ylabel('Synthetic label')
    for i in range(2):
        for j in range(2):plt.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=12)
    plt.title('Selected: '+chosen)
    plt.tight_layout();plt.savefig(OUT5/'selected_confusion_matrix.png',dpi=200);plt.close()

    try:
        e_sample=s5_features(s5_generate(400 if FAST else 1000,SEED+503),True)
        xgb_model=trained['Regularized XGBoost']
        contrib=xgb_model.get_booster().predict(xgb.DMatrix(e_sample),pred_contribs=True)
        shap=np.abs(contrib[:,:-1]).mean(axis=0)
        imp=pd.DataFrame({'feature':e_sample.columns,'mean_abs_SHAP':shap})
        imp=imp.sort_values('mean_abs_SHAP',ascending=False)
        imp.to_csv(OUT5/'xgboost_component_SHAP.csv',index=False)
        imp2=imp.head(15).sort_values('mean_abs_SHAP')
        plt.figure(figsize=(8,5));plt.barh(imp2.feature,imp2.mean_abs_SHAP)
        plt.xlabel('Mean |TreeSHAP| (XGBoost component; raw margin)')
        plt.tight_layout();plt.savefig(OUT5/'xgboost_component_SHAP.png',dpi=200);plt.close()
    except Exception as e:
        warnings.warn('SHAP component explanation failed: '+str(e))

    # --------- Save models, source, complete result tables, and ZIP ---------
    joblib.dump(baseline,OUT5/'manuscript_style_baseline.joblib',compress=3)
    if chosen in trained:joblib.dump(trained[chosen],OUT5/'selected_model.joblib',compress=3)
    elif chosen in ('OOF Logistic Stack','Equal-Weight Blend'):
        joblib.dump({'models':{n:trained[n] for n in stack_members},
                     'meta':meta if chosen=='OOF Logistic Stack' else None,
                     'members':stack_members,'name':chosen,'threshold':chosen_t},
                    OUT5/'selected_ensemble.joblib',compress=3)
    else:joblib.dump(baseline,OUT5/'selected_model.joblib',compress=3)

    summary={'scope':'Synthetic CKD classification only; not real clinical diagnosis',
             'data_origin':origin,'seed':SEED,'records':len(raw_df),
             'prior_benchmark_test_rows_deliberately_excluded':len(_unused_test),
             'train_rows':len(i_tr),'validation_rows':len(i_val),
             'oof_folds':FOLDS,'selected_model':chosen,
             'selection':'highest validation accuracy, then ROC-AUC; thresholds chosen on validation only',
             'selected_threshold':chosen_t,'baseline_validation_threshold':baseline_threshold,
             'new_independent_cohort_seeds':[s for s,_,_ in new_seeds],
             'baseline_original_manuscript_results_are_not_reproduced':True,
             'interpretation':'Changing synthetic-data generators cannot establish superiority over the manuscript; any gains here are limited to this simulation.',
             'duration_seconds':round(time.time()-T0,1)}
    (OUT5/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (OUT5/'README.txt').write_text(
        'STAGE 5: Development-only cross-fitted stacking and validation selection. '
        'The former benchmark test set is excluded. The manuscript XGBoost+ADASYN '
        'method is refitted on the same development training records for a fair control. '
        'The fresh generated cohorts are synthetic and not clinical external validation. '
        'Do not interpret any numerical increase over the published 86.37% as a '
        'direct improvement over its unavailable original dataset.\n',encoding='utf-8')
    try:
        ip=get_ipython()
        history=getattr(ip.history_manager,'input_hist_raw',[])
        matching=[s for s in history if '# CKD STAGE 5 -- SINGLE KAGGLE CELL' in s
                  and 'def run_ckd_stage5' in s]
        if matching:
            src=max(matching,key=len)
            (OUT5/'Stage5_Complete_Source.py').write_text(src,encoding='utf-8')
            nb={'cells':[{'cell_type':'code','execution_count':None,'metadata':{},
                          'outputs':[],'source':src.splitlines(keepends=True)}],
                'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
                'nbformat':4,'nbformat_minor':5}
            (OUT5/'Stage5_Complete_Source.ipynb').write_text(json.dumps(nb),encoding='utf-8')
    except Exception as error:
        try:
            if '__file__' in globals():
                (OUT5/'Stage5_Complete_Source.py').write_text(
                    Path(__file__).read_text(encoding='utf-8'),encoding='utf-8')
        except Exception:
            print('Notebook source archival note:',str(error)[:120])
    zip_name=ROOT/'CKD_Stage5_Independent_Stacking.zip'
    with zipfile.ZipFile(zip_name,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for f in OUT5.rglob('*'):
            if f.is_file():archive.write(f,f.relative_to(ROOT))
    print('\nSTAGE 5 COMPLETE | frozen candidate:',chosen,
          '| independent cohort A accuracy:',round(sel['metrics']['accuracy'],5),flush=True)
    print('ZIP:',zip_name, '| size MB:',round(zip_name.stat().st_size/1048576,2))
    try:
        from IPython.display import display,FileLink
        display(FileLink(str(zip_name)))
    except ImportError:pass
    return summary

CKD_STAGE5_SUMMARY = run_ckd_stage5()