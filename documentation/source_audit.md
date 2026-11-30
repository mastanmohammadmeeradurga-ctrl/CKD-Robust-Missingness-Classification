# Source audit

Original source bytes are preserved. Line numbers refer to files under source_code/.


## source_code/CKD_Experiment_Program.py

```text
7: import sys, subprocess, importlib.util, json, time, warnings, zipfile, os
8: from pathlib import Path
14: import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib, xgboost as xgb
15: from imblearn.over_sampling import ADASYN
16: from imblearn.pipeline import Pipeline as ImbPipeline
17: from sklearn.preprocessing import StandardScaler
18: from sklearn.pipeline import make_pipeline
19: from sklearn.linear_model import LogisticRegression
20: from sklearn.ensemble import RandomForestClassifier
21: from sklearn.model_selection import train_test_split, StratifiedKFold
22: from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
24: from lightgbm import LGBMClassifier
25: from catboost import CatBoostClassifier
29: SEED, N, N_EXTERNAL = 20261127, (5000 if FAST else 100000), (1500 if FAST else 20000)
30: ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('/mnt/data')
80:                tree_method='hist', device=DEVICE, random_state=SEED, n_jobs=2)
83:     if adasyn: steps.append(('adasyn',ADASYN(random_state=SEED,n_neighbors=5)))
127: df = generate(N,SEED,noise=1.0)
130: X_dev,X_test,y_dev,y_test=train_test_split(X,y,test_size=.20,stratify=y,random_state=SEED)
131: X_tr,X_val,y_tr,y_val=train_test_split(X_dev,y_dev,test_size=.20,stratify=y_dev,random_state=SEED+1)
167: cv=StratifiedKFold(n_splits=(2 if FAST else 5),shuffle=True,random_state=SEED)
189:               make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=1500,random_state=SEED)))
192:     n_jobs=-1,random_state=SEED))
196:     random_state=SEED,device_type='cpu',n_jobs=2,verbosity=-1))
200:           random_seed=SEED,verbose=False,allow_writing_files=False,
206:           loss_function='Logloss',random_seed=SEED,verbose=False,
239:     ext=generate(N_EXTERNAL,SEED+150,noise=noise)
248: print('\nINDEPENDENT NEW-SEED COHORT RESULTS:')
252: r=np.random.default_rng(SEED+88)
285:     idx=np.random.default_rng(SEED).choice(len(X_test),min(1000,len(X_test)),replace=False)
304:          'seed':SEED,'records':N,'external_records':N_EXTERNAL,
347:     from IPython.display import display,FileLink
```


## source_code/Stage5_Complete_Source.py

```text
6: import sys, subprocess, importlib.util, json, zipfile, warnings, time
7: from pathlib import Path
13: import numpy as np
14: import pandas as pd
15: import matplotlib.pyplot as plt
16: import joblib, xgboost as xgb
17: from lightgbm import LGBMClassifier
18: from catboost import CatBoostClassifier
19: from imblearn.over_sampling import ADASYN
20: from imblearn.pipeline import Pipeline as ImbPipeline
21: from sklearn.pipeline import make_pipeline
22: from sklearn.preprocessing import StandardScaler
23: from sklearn.model_selection import train_test_split, StratifiedKFold
24: from sklearn.linear_model import LogisticRegression
25: from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
27: from scipy.stats import binomtest
31:     SEED = 20261127    # SAME seed as the preceding independent-benchmark experiment
36:     ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('/mnt/data')
135:             raw_df = s5_generate(N,SEED)
138:         raw_df = s5_generate(N,SEED)
145:     i_dev,_unused_test = train_test_split(all_indices,test_size=.20,stratify=y,random_state=SEED)
146:     i_tr,i_val = train_test_split(i_dev,test_size=.20,stratify=y.iloc[i_dev],random_state=SEED+1)
159:                    tree_method='hist',device=device,random_state=SEED,n_jobs=2)
161:                 ('adasyn',ADASYN(random_state=SEED,n_neighbors=5)),
194:     cv=StratifiedKFold(n_splits=FOLDS,shuffle=True,random_state=SEED+15)
201:             mdl=s5_model(name,SEED+100+j*10+fold)
204:         final=s5_model(name,SEED+1000+j)
209:     meta=LogisticRegression(C=.15,max_iter=1000,random_state=SEED+60)
215:     cb=s5_model('CatBoost',SEED+1100)
245:     new_seeds = [(SEED+500,'new_seed_A',1.0),
246:                  (SEED+501,'new_seed_B',1.0),
247:                  (SEED+502,'increased_measurement_noise',1.3)]
274:                 rng=np.random.default_rng(SEED+888)
318:         e_sample=s5_features(s5_generate(400 if FAST else 1000,SEED+503),True)
343:              'data_origin':origin,'seed':SEED,'records':len(raw_df),
389:         from IPython.display import display,FileLink
```


## source_code/Stage6_Complete_Source.py

```text
3: # A labeled real CKD CSV under /kaggle/input is preferred. If none exists,
6: import sys, subprocess, importlib.util, os, re, json, zipfile, warnings, time, shutil
7: from pathlib import Path
11: import numpy as np
12: import pandas as pd
13: import matplotlib.pyplot as plt
14: import joblib
15: import xgboost as xgb
16: from imblearn.over_sampling import ADASYN
17: from imblearn.pipeline import Pipeline as ImbPipeline
18: from sklearn.pipeline import Pipeline
19: from sklearn.impute import SimpleImputer
20: from sklearn.preprocessing import StandardScaler
21: from sklearn.linear_model import LogisticRegression
22: from sklearn.model_selection import train_test_split
23: from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
25: from scipy.stats import binomtest
29: CKD_REAL_DATA_CSV = os.environ.get('CKD_REAL_DATA_CSV', '')  # or set '/kaggle/input/ckd-data/kidney_disease.csv'
31: CKD_SEED = 20261127
32: CKD_ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('/mnt/data')
35: if CKD_OUT6.exists(): shutil.rmtree(CKD_OUT6)
41:     rng = np.random.default_rng(CKD_SEED)
77:         if CKD_REAL_DATA_CSV:
78:             p = Path(CKD_REAL_DATA_CSV)
80:                 raise FileNotFoundError('Explicit CKD_REAL_DATA_CSV does not exist: '+str(p))
82:         folder = Path('/kaggle/input')
171:                 all_records=stage5_simulator(n_sim,CKD_SEED)
173:             all_records=stage5_simulator(n_sim,CKD_SEED)
183:         dev,unused=train_test_split(indices,test_size=.2,random_state=CKD_SEED,stratify=label)
184:         itr,ival=train_test_split(dev,test_size=.2,random_state=CKD_SEED+1,stratify=label[dev])
187:         dev,itest=train_test_split(indices,test_size=.2,random_state=CKD_SEED+704,stratify=label)
188:         itr,ival=train_test_split(dev,test_size=.2,random_state=CKD_SEED+705,stratify=label[dev])
231:         tree_method='hist',device=device,random_state=CKD_SEED,n_jobs=2)
233:         ('scale',StandardScaler()),('adasyn',ADASYN(random_state=CKD_SEED,n_neighbors=5)),
248:         random_state=CKD_SEED))])
296:                 apply_missing(train_sets['robust'],.08,CKD_SEED+201+j),
297:                 apply_missing(train_sets['robust'],.18,CKD_SEED+301+j)]
304:             monotone_constraints=monotone,random_state=CKD_SEED+400+j,n_jobs=2)
344:         p10=get_prob(k,stress_frames(.10,CKD_SEED+511))
345:         p20=get_prob(k,stress_frames(.20,CKD_SEED+512))
361:             fresh=stage5_simulator(cohort_n,CKD_SEED+s)
364:         shifted=stage5_simulator(cohort_n,CKD_SEED+803,noise=1.30)
377:             stress_seed=CKD_SEED+10000+cohort_i*100+int(rate*100)
395:                     z=np.random.default_rng(CKD_SEED+13000+cohort_i)
490:         'fresh_synthetic_seeds':[CKD_SEED+801,CKD_SEED+802,CKD_SEED+803] if synthetic else [],
524:         from IPython.display import display,FileLink
```


## source_code/Stage7_Complete_Source.py

```text
6: import os, sys, json, time, zipfile, shutil, warnings, subprocess, importlib.util
7: from pathlib import Path
11: import numpy as np
12: import pandas as pd
13: import matplotlib.pyplot as plt
14: import joblib
15: import xgboost as xgb
16: from sklearn.model_selection import train_test_split
17: from sklearn.impute import SimpleImputer
18: from sklearn.preprocessing import StandardScaler
19: from sklearn.pipeline import Pipeline
20: from sklearn.linear_model import LogisticRegression
21: from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
23: from imblearn.over_sampling import ADASYN
24: from imblearn.pipeline import Pipeline as ImbPipeline
25: from scipy.stats import binomtest
27: CKD7_SEED = 20261127
29: CKD7_REAL_CSV = os.environ.get('CKD7_REAL_CSV', '')  # optional, explicit compatible labeled clinical CSV
30: CKD7_ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('/mnt/data')
32: if CKD7_OUT.exists(): shutil.rmtree(CKD7_OUT)
81:     if CKD7_REAL_CSV:
82:         p = Path(CKD7_REAL_CSV)
83:         if not p.is_file(): raise FileNotFoundError(f'CKD7_REAL_CSV not found: {p}')
111:                 all_data = stage6_simulator(n_train_source, CKD7_SEED)
113:                 source_description = f'original Stage-6 generator, seed {CKD7_SEED}'
115:             all_data = stage6_simulator(n_train_source, CKD7_SEED)
117:             source_description = f'original Stage-6 generator, seed {CKD7_SEED}'
118:     is_synthetic = not bool(CKD7_REAL_CSV)
127:             stratify=y,random_state=CKD7_SEED)
129:             stratify=y[development],random_state=CKD7_SEED+1)
133:             stratify=y,random_state=CKD7_SEED+704)
135:             stratify=y[development],random_state=CKD7_SEED+705)
212:         tree_method='hist',device=device,random_state=CKD7_SEED,n_jobs=2)
216:         ('adasyn',ADASYN(random_state=CKD7_SEED,n_neighbors=5)),
230:         ('model',LogisticRegression(C=.3,max_iter=1700,random_state=CKD7_SEED))])
235:         mask_raw(train_raw,.08,CKD7_SEED+201),
236:         mask_raw(train_raw,.18,CKD7_SEED+301)
250:         m=xgb_model(constrained=constrained,seed=CKD7_SEED+400)
258:             train_raw,mask_raw(train_raw,.08,CKD7_SEED+201+j*100),
259:             mask_raw(train_raw,.18,CKD7_SEED+301+j*100)
261:         m=xgb_model(constrained=True,seed=CKD7_SEED+400+j)
316:         cohorts=[(f'new_seed_{s}',stage6_simulator(n_cohort,CKD7_SEED+s,
335:             seed=CKD7_SEED+16000+ci*1000+int(missing_rate*100)
362:                 rng=np.random.default_rng(CKD7_SEED+19000+ci*1000+
442:     stressed=mask_raw(initial,.20,CKD7_SEED+16000+0*1000+20)
484:         'model_names':names,'cohort_seeds':([CKD7_SEED+s for s in (1601,1602,1603)] if is_synthetic else []),
544:         from IPython.display import display,FileLink
```

## Original mastan-sir.ipynb

Cell numbers are 1-based and lines are local to each cell.

### Cell 1

```text
7: import sys, subprocess, importlib.util
13: import json, time, warnings
14: from pathlib import Path
15: import numpy as np
16: import pandas as pd
17: import matplotlib.pyplot as plt
18: import joblib
19: import shap
20: import xgboost as xgb
21: from imblearn.over_sampling import ADASYN
22: from imblearn.pipeline import Pipeline
23: from sklearn.base import BaseEstimator, TransformerMixin
24: from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
25: from sklearn.preprocessing import StandardScaler
26: from sklearn.linear_model import LogisticRegression
27: from sklearn.ensemble import RandomForestClassifier
28: from sklearn.svm import SVC
29: from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
34: SEED = 42
39: OUT = Path('/kaggle/working/CKD_Complete_Experiment')
44: rng = np.random.default_rng(SEED)
52:                           objective='binary:logistic', random_state=SEED)
104: df=simulate(N_RECORDS, SEED)
107:                                        stratify=df['CKD'],random_state=SEED)
116:          eval_metric='logloss',random_state=SEED,n_jobs=2)
119:     if resample: steps.append(('adasyn',ADASYN(random_state=SEED,n_neighbors=5)))
126:         scoring='roc_auc',cv=StratifiedKFold(5,shuffle=True,random_state=SEED),
161: bases=[('Logistic regression',LogisticRegression(max_iter=1500,random_state=SEED)),
162:        ('Random Forest',RandomForestClassifier(n_estimators=300,n_jobs=-1,random_state=SEED))]
189: from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
232: ix=np.random.default_rng(SEED).choice(len(Xtest),min(N_SHAP,len(Xtest)),replace=False)
262:          'seed':SEED,'n_records':N_RECORDS,'development_size':len(Xdev),
272: import shutil
```

### Cell 2

```text
```

### Cell 3

```text
7: import json, warnings, shutil
8: from pathlib import Path
9: import numpy as np
10: import pandas as pd
11: import matplotlib.pyplot as plt
12: import joblib
13: import xgboost as xgb
14: import shap
15: from sklearn.base import BaseEstimator, TransformerMixin, clone
16: from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
17: from sklearn.preprocessing import StandardScaler
18: from sklearn.linear_model import LogisticRegression
19: from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
22: from imblearn.pipeline import Pipeline as ImbPipeline
23: from imblearn.over_sampling import ADASYN
25: required = ['Xdev', 'Xtest', 'ydev', 'ytest', 'RAW', 'saved', 'SEED']
30: STAGE2 = Path('/kaggle/working/CKD_Improvement_Stage2')
35: RS = int(SEED)
```

### Cell 4

```text
25: import json
26: import shutil
27: from pathlib import Path
28: import numpy as np
29: import pandas as pd
30: import matplotlib.pyplot as plt
31: import joblib
32: from sklearn.linear_model import LogisticRegression
33: from sklearn.isotonic import IsotonicRegression
34: from sklearn.model_selection import train_test_split
35: from sklearn.calibration import calibration_curve
36: from sklearn.metrics import (
44:     'Xfit','Xval','Xtest','yval','ytest','SEED','WINNER',
53: OUT3 = Path('/kaggle/working/CKD_Stage3_Calibration_Threshold')
55: SEED3 = int(SEED) + 202
95:     indices, test_size=.5, random_state=SEED3, stratify=y_val_arr)
97:     idx_remaining, test_size=.5, random_state=SEED3 + 1,
137:                            random_state=SEED3)
290: bootstrap_rng=np.random.default_rng(SEED3+19)
```

### Cell 5

```text
25: import json
26: import shutil
27: from pathlib import Path
28: import numpy as np
29: import pandas as pd
30: import matplotlib.pyplot as plt
31: import joblib
32: from sklearn.linear_model import LogisticRegression
33: from sklearn.isotonic import IsotonicRegression
34: from sklearn.model_selection import train_test_split
35: from sklearn.calibration import calibration_curve
36: from sklearn.metrics import (
44:     'Xfit','Xval','Xtest','yval','ytest','SEED','WINNER',
53: OUT3 = Path('/kaggle/working/CKD_Stage3_Calibration_Threshold')
55: SEED3 = int(SEED) + 202
95:     indices, test_size=.5, random_state=SEED3, stratify=y_val_arr)
97:     idx_remaining, test_size=.5, random_state=SEED3 + 1,
137:                            random_state=SEED3)
290: bootstrap_rng=np.random.default_rng(SEED3+19)
```

### Cell 6

```text
7: import sys, subprocess, importlib.util, json, time, warnings, zipfile, os
8: from pathlib import Path
14: import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib, xgboost as xgb
15: from imblearn.over_sampling import ADASYN
16: from imblearn.pipeline import Pipeline as ImbPipeline
17: from sklearn.preprocessing import StandardScaler
18: from sklearn.pipeline import make_pipeline
19: from sklearn.linear_model import LogisticRegression
20: from sklearn.ensemble import RandomForestClassifier
21: from sklearn.model_selection import train_test_split, StratifiedKFold
22: from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
24: from lightgbm import LGBMClassifier
25: from catboost import CatBoostClassifier
29: SEED, N, N_EXTERNAL = 20261127, (5000 if FAST else 100000), (1500 if FAST else 20000)
30: ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('/mnt/data')
80:                tree_method='hist', device=DEVICE, random_state=SEED, n_jobs=2)
83:     if adasyn: steps.append(('adasyn',ADASYN(random_state=SEED,n_neighbors=5)))
127: df = generate(N,SEED,noise=1.0)
130: X_dev,X_test,y_dev,y_test=train_test_split(X,y,test_size=.20,stratify=y,random_state=SEED)
131: X_tr,X_val,y_tr,y_val=train_test_split(X_dev,y_dev,test_size=.20,stratify=y_dev,random_state=SEED+1)
167: cv=StratifiedKFold(n_splits=(2 if FAST else 5),shuffle=True,random_state=SEED)
189:               make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=1500,random_state=SEED)))
192:     n_jobs=-1,random_state=SEED))
196:     random_state=SEED,device_type='cpu',n_jobs=2,verbosity=-1))
200:           random_seed=SEED,verbose=False,allow_writing_files=False,
206:           loss_function='Logloss',random_seed=SEED,verbose=False,
239:     ext=generate(N_EXTERNAL,SEED+150,noise=noise)
248: print('\nINDEPENDENT NEW-SEED COHORT RESULTS:')
252: r=np.random.default_rng(SEED+88)
285:     idx=np.random.default_rng(SEED).choice(len(X_test),min(1000,len(X_test)),replace=False)
304:          'seed':SEED,'records':N,'external_records':N_EXTERNAL,
347:     from IPython.display import display,FileLink
```

### Cell 7

```text
6: import sys, subprocess, importlib.util, json, zipfile, warnings, time
7: from pathlib import Path
13: import numpy as np
14: import pandas as pd
15: import matplotlib.pyplot as plt
16: import joblib, xgboost as xgb
17: from lightgbm import LGBMClassifier
18: from catboost import CatBoostClassifier
19: from imblearn.over_sampling import ADASYN
20: from imblearn.pipeline import Pipeline as ImbPipeline
21: from sklearn.pipeline import make_pipeline
22: from sklearn.preprocessing import StandardScaler
23: from sklearn.model_selection import train_test_split, StratifiedKFold
24: from sklearn.linear_model import LogisticRegression
25: from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
27: from scipy.stats import binomtest
31:     SEED = 20261127    # SAME seed as the preceding independent-benchmark experiment
36:     ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('/mnt/data')
135:             raw_df = s5_generate(N,SEED)
138:         raw_df = s5_generate(N,SEED)
145:     i_dev,_unused_test = train_test_split(all_indices,test_size=.20,stratify=y,random_state=SEED)
146:     i_tr,i_val = train_test_split(i_dev,test_size=.20,stratify=y.iloc[i_dev],random_state=SEED+1)
159:                    tree_method='hist',device=device,random_state=SEED,n_jobs=2)
161:                 ('adasyn',ADASYN(random_state=SEED,n_neighbors=5)),
194:     cv=StratifiedKFold(n_splits=FOLDS,shuffle=True,random_state=SEED+15)
201:             mdl=s5_model(name,SEED+100+j*10+fold)
204:         final=s5_model(name,SEED+1000+j)
209:     meta=LogisticRegression(C=.15,max_iter=1000,random_state=SEED+60)
215:     cb=s5_model('CatBoost',SEED+1100)
245:     new_seeds = [(SEED+500,'new_seed_A',1.0),
246:                  (SEED+501,'new_seed_B',1.0),
247:                  (SEED+502,'increased_measurement_noise',1.3)]
274:                 rng=np.random.default_rng(SEED+888)
318:         e_sample=s5_features(s5_generate(400 if FAST else 1000,SEED+503),True)
343:              'data_origin':origin,'seed':SEED,'records':len(raw_df),
389:         from IPython.display import display,FileLink
```

### Cell 8

```text
3: # A labeled real CKD CSV under /kaggle/input is preferred. If none exists,
6: import sys, subprocess, importlib.util, os, re, json, zipfile, warnings, time, shutil
7: from pathlib import Path
11: import numpy as np
12: import pandas as pd
13: import matplotlib.pyplot as plt
14: import joblib
15: import xgboost as xgb
16: from imblearn.over_sampling import ADASYN
17: from imblearn.pipeline import Pipeline as ImbPipeline
18: from sklearn.pipeline import Pipeline
19: from sklearn.impute import SimpleImputer
20: from sklearn.preprocessing import StandardScaler
21: from sklearn.linear_model import LogisticRegression
22: from sklearn.model_selection import train_test_split
23: from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
25: from scipy.stats import binomtest
29: CKD_REAL_DATA_CSV = os.environ.get('CKD_REAL_DATA_CSV', '')  # or set '/kaggle/input/ckd-data/kidney_disease.csv'
31: CKD_SEED = 20261127
32: CKD_ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('/mnt/data')
35: if CKD_OUT6.exists(): shutil.rmtree(CKD_OUT6)
41:     rng = np.random.default_rng(CKD_SEED)
82:         folder = Path('/kaggle/input')
171:                 all_records=stage5_simulator(n_sim,CKD_SEED)
173:             all_records=stage5_simulator(n_sim,CKD_SEED)
183:         dev,unused=train_test_split(indices,test_size=.2,random_state=CKD_SEED,stratify=label)
184:         itr,ival=train_test_split(dev,test_size=.2,random_state=CKD_SEED+1,stratify=label[dev])
187:         dev,itest=train_test_split(indices,test_size=.2,random_state=CKD_SEED+704,stratify=label)
188:         itr,ival=train_test_split(dev,test_size=.2,random_state=CKD_SEED+705,stratify=label[dev])
231:         tree_method='hist',device=device,random_state=CKD_SEED,n_jobs=2)
233:         ('scale',StandardScaler()),('adasyn',ADASYN(random_state=CKD_SEED,n_neighbors=5)),
248:         random_state=CKD_SEED))])
296:                 apply_missing(train_sets['robust'],.08,CKD_SEED+201+j),
297:                 apply_missing(train_sets['robust'],.18,CKD_SEED+301+j)]
304:             monotone_constraints=monotone,random_state=CKD_SEED+400+j,n_jobs=2)
344:         p10=get_prob(k,stress_frames(.10,CKD_SEED+511))
345:         p20=get_prob(k,stress_frames(.20,CKD_SEED+512))
361:             fresh=stage5_simulator(cohort_n,CKD_SEED+s)
364:         shifted=stage5_simulator(cohort_n,CKD_SEED+803,noise=1.30)
377:             stress_seed=CKD_SEED+10000+cohort_i*100+int(rate*100)
395:                     z=np.random.default_rng(CKD_SEED+13000+cohort_i)
490:         'fresh_synthetic_seeds':[CKD_SEED+801,CKD_SEED+802,CKD_SEED+803] if synthetic else [],
524:         from IPython.display import display,FileLink
```

### Cell 9

```text
6: import os, sys, json, time, zipfile, shutil, warnings, subprocess, importlib.util
7: from pathlib import Path
11: import numpy as np
12: import pandas as pd
13: import matplotlib.pyplot as plt
14: import joblib
15: import xgboost as xgb
16: from sklearn.model_selection import train_test_split
17: from sklearn.impute import SimpleImputer
18: from sklearn.preprocessing import StandardScaler
19: from sklearn.pipeline import Pipeline
20: from sklearn.linear_model import LogisticRegression
21: from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
23: from imblearn.over_sampling import ADASYN
24: from imblearn.pipeline import Pipeline as ImbPipeline
25: from scipy.stats import binomtest
27: CKD7_SEED = 20261127
30: CKD7_ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('/mnt/data')
32: if CKD7_OUT.exists(): shutil.rmtree(CKD7_OUT)
111:                 all_data = stage6_simulator(n_train_source, CKD7_SEED)
113:                 source_description = f'original Stage-6 generator, seed {CKD7_SEED}'
115:             all_data = stage6_simulator(n_train_source, CKD7_SEED)
117:             source_description = f'original Stage-6 generator, seed {CKD7_SEED}'
127:             stratify=y,random_state=CKD7_SEED)
129:             stratify=y[development],random_state=CKD7_SEED+1)
133:             stratify=y,random_state=CKD7_SEED+704)
135:             stratify=y[development],random_state=CKD7_SEED+705)
212:         tree_method='hist',device=device,random_state=CKD7_SEED,n_jobs=2)
216:         ('adasyn',ADASYN(random_state=CKD7_SEED,n_neighbors=5)),
230:         ('model',LogisticRegression(C=.3,max_iter=1700,random_state=CKD7_SEED))])
235:         mask_raw(train_raw,.08,CKD7_SEED+201),
236:         mask_raw(train_raw,.18,CKD7_SEED+301)
250:         m=xgb_model(constrained=constrained,seed=CKD7_SEED+400)
258:             train_raw,mask_raw(train_raw,.08,CKD7_SEED+201+j*100),
259:             mask_raw(train_raw,.18,CKD7_SEED+301+j*100)
261:         m=xgb_model(constrained=True,seed=CKD7_SEED+400+j)
316:         cohorts=[(f'new_seed_{s}',stage6_simulator(n_cohort,CKD7_SEED+s,
335:             seed=CKD7_SEED+16000+ci*1000+int(missing_rate*100)
362:                 rng=np.random.default_rng(CKD7_SEED+19000+ci*1000+
442:     stressed=mask_raw(initial,.20,CKD7_SEED+16000+0*1000+20)
484:         'model_names':names,'cohort_seeds':([CKD7_SEED+s for s in (1601,1602,1603)] if is_synthetic else []),
544:         from IPython.display import display,FileLink
```

### Cell 10

```text
6: import os, sys, json, time, zipfile, shutil, warnings, subprocess, importlib.util
7: from pathlib import Path
11: import numpy as np
12: import pandas as pd
13: import matplotlib.pyplot as plt
14: import joblib
15: import xgboost as xgb
16: from sklearn.model_selection import train_test_split
17: from sklearn.impute import SimpleImputer
18: from sklearn.preprocessing import StandardScaler
19: from sklearn.pipeline import Pipeline
20: from sklearn.linear_model import LogisticRegression
21: from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
23: from imblearn.over_sampling import ADASYN
24: from imblearn.pipeline import Pipeline as ImbPipeline
25: from scipy.stats import binomtest
27: CKD7_SEED = 20261127
30: CKD7_ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('/mnt/data')
32: if CKD7_OUT.exists(): shutil.rmtree(CKD7_OUT)
111:                 all_data = stage6_simulator(n_train_source, CKD7_SEED)
113:                 source_description = f'original Stage-6 generator, seed {CKD7_SEED}'
115:             all_data = stage6_simulator(n_train_source, CKD7_SEED)
117:             source_description = f'original Stage-6 generator, seed {CKD7_SEED}'
127:             stratify=y,random_state=CKD7_SEED)
129:             stratify=y[development],random_state=CKD7_SEED+1)
133:             stratify=y,random_state=CKD7_SEED+704)
135:             stratify=y[development],random_state=CKD7_SEED+705)
212:         tree_method='hist',device=device,random_state=CKD7_SEED,n_jobs=2)
216:         ('adasyn',ADASYN(random_state=CKD7_SEED,n_neighbors=5)),
230:         ('model',LogisticRegression(C=.3,max_iter=1700,random_state=CKD7_SEED))])
235:         mask_raw(train_raw,.08,CKD7_SEED+201),
236:         mask_raw(train_raw,.18,CKD7_SEED+301)
250:         m=xgb_model(constrained=constrained,seed=CKD7_SEED+400)
258:             train_raw,mask_raw(train_raw,.08,CKD7_SEED+201+j*100),
259:             mask_raw(train_raw,.18,CKD7_SEED+301+j*100)
261:         m=xgb_model(constrained=True,seed=CKD7_SEED+400+j)
316:         cohorts=[(f'new_seed_{s}',stage6_simulator(n_cohort,CKD7_SEED+s,
335:             seed=CKD7_SEED+16000+ci*1000+int(missing_rate*100)
362:                 rng=np.random.default_rng(CKD7_SEED+19000+ci*1000+
442:     stressed=mask_raw(initial,.20,CKD7_SEED+16000+0*1000+20)
484:         'model_names':names,'cohort_seeds':([CKD7_SEED+s for s in (1601,1602,1603)] if is_synthetic else []),
544:         from IPython.display import display,FileLink
```
