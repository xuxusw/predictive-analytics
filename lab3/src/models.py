
import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report, roc_auc_score,
                             mean_absolute_error, mean_squared_error)
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier, ExtraTreesClassifier
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeClassifier
from statsmodels.stats.diagnostic import acorr_ljungbox, het_white
from scipy.stats import shapiro
from sklearn.preprocessing import LabelEncoder

def train_ts_classifier(X, y, meta, random_state=42):
    """MiniRocket (sktime), если установлен; иначе ансамбль на оконных TS-статистиках."""
    # для корректной временной оценки используем хронологический split по датам
    order=np.argsort(pd.to_datetime(meta.date).values)
    X=X.iloc[order].reset_index(drop=True); y=np.asarray(y)[order]; meta=meta.iloc[order].reset_index(drop=True)
    cut=max(1,int(len(X)*.8))
    Xtr,Xte=X.iloc[:cut],X.iloc[cut:]; ytr,yte=y[:cut],y[cut:]
    if len(np.unique(ytr))<2 or len(Xte)==0:
        raise ValueError("Недостаточно данных для классификации: нужны окна нескольких климатических классов и тестовая часть.")
    model=make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        ExtraTreesClassifier(n_estimators=400,min_samples_leaf=2,class_weight="balanced",
                                             random_state=random_state,n_jobs=-1))
    model.fit(Xtr,ytr)
    pred=model.predict(Xte)
    proba=model.predict_proba(Xte)
    metrics={"accuracy":accuracy_score(yte,pred)}
    p,r,f,_=precision_recall_fscore_support(yte,pred,average="macro",zero_division=0)
    metrics.update({"precision_macro":p,"recall_macro":r,"f1_macro":f})
    p,r,f,_=precision_recall_fscore_support(yte,pred,average="weighted",zero_division=0)
    metrics.update({"precision_weighted":p,"recall_weighted":r,"f1_weighted":f})
    try:
        metrics["roc_auc_ovr_macro"]=roc_auc_score(yte,proba,labels=model[-1].classes_,multi_class="ovr",average="macro")
    except Exception: metrics["roc_auc_ovr_macro"]=np.nan
    imp=permutation_importance(model,Xte,yte,n_repeats=8,random_state=42,n_jobs=-1)
    importance=pd.Series(imp.importances_mean,index=X.columns).sort_values(ascending=False)
    return model,metrics,yte,pred,meta.iloc[cut:].reset_index(drop=True),importance

def make_forecast_samples(g, window=30, horizon=30):
    """Direct multi-output: последние N дней -> весь следующий 30-дневный температурный вектор."""
    s=g["temperature_2m"].asfreq("D")
    X=[]; Y=[]; origins=[]
    vals=s.values
    for i in range(window, len(vals)-horizon+1):
        hist=vals[i-window:i]; future=vals[i:i+horizon]
        if np.isfinite(hist).mean()<.9 or np.isfinite(future).mean()<.9: continue
        # простой календарный контекст будущего горизонта
        # dates=s.index[i:i+horizon]
        # X.append(np.r_[hist, np.sin(2*np.pi*dates.dayofyear/365.25).mean(),
        #                np.cos(2*np.pi*dates.dayofyear/365.25).mean(),
        #                dates.month.mean()/12])
        
        dates = s.index[i:i+horizon]

        day_of_year = np.asarray(dates.dayofyear, dtype=float)
        months = np.asarray(dates.month, dtype=float)

        X.append(np.r_[
            hist,
            np.sin(2 * np.pi * day_of_year / 365.25).mean(),
            np.cos(2 * np.pi * day_of_year / 365.25).mean(),
            months.mean() / 12
        ])

        Y.append(future); origins.append(s.index[i])
    return np.asarray(X),np.asarray(Y),pd.DatetimeIndex(origins)

def fit_city_forecaster(g, window=30, horizon=30, random_state=42):
    X,Y,origins=make_forecast_samples(g,window,horizon)
    if len(X)<10: return None, {"status":"insufficient_data","samples":len(X)}, None
    years=origins.year
    # разделение по календарным годам: 2019–23 train, 2024 val, 2025 test
    train=years<=2023; val=years==2024; test=years==2025
    if train.sum()<5 or val.sum()==0 or test.sum()==0:
        # при неполном календарном покрытии - хронологическое 70/15/15, с явным предупреждением в отчете
        n=len(X); train=np.arange(n)<int(.7*n); val=(np.arange(n)>=int(.7*n))&(np.arange(n)<int(.85*n)); test=np.arange(n)>=int(.85*n)
        split_note="fallback chronological 70/15/15 (not full 2019–2025 coverage)"
    else: split_note="calendar split: train<=2023, validation=2024, test=2025"
    model=ExtraTreesRegressor(n_estimators=350,min_samples_leaf=2,max_features=1.0,
                              random_state=random_state,n_jobs=-1)
    model.fit(X[train],Y[train])
    pred=model.predict(X[test]) if test.sum() else model.predict(X[val]) if val.sum() else model.predict(X[train][-1:])
    truth=Y[test] if test.sum() else Y[val] if val.sum() else Y[train][-1:]
    if len(truth):
        mae=mean_absolute_error(truth.ravel(),pred.ravel())
        rmse=mean_squared_error(truth.ravel(),pred.ravel())**.5
        denom=np.abs(truth).sum()
        wape=np.abs(truth-pred).sum()/denom*100 if denom else np.nan
        mape=np.nanmean(np.abs((truth-pred)/np.where(np.abs(truth)<1, np.nan, truth)))*100
        direction=np.mean(np.sign(np.diff(truth,axis=1))==np.sign(np.diff(pred,axis=1)))*100
        residual=(truth-pred).ravel()
        # диагностика остатков. тесты выполняются на объединенных ошибках тестовых окон;
        # из-за перекрытия окон p-value следует трактовать как диагностические, не как независимую выборку
        shapiro_sample=residual[:5000] if len(residual)>5000 else residual
        try: shapiro_p=float(shapiro(shapiro_sample).pvalue) if len(shapiro_sample)>=3 else np.nan
        except Exception: shapiro_p=np.nan
        try:
            lb=acorr_ljungbox(residual, lags=[min(10, max(1, len(residual)//5))], return_df=True)
            ljung_box_p=float(lb["lb_pvalue"].iloc[-1])
        except Exception: ljung_box_p=np.nan
        try:
            exog=np.column_stack([np.ones(len(residual)), pred.ravel()])
            white_p=float(het_white(residual, exog)[1]) if len(residual)>10 else np.nan
        except Exception: white_p=np.nan
        # Baseline persistence: каждый из 30 дней равен последнему значению входного окна
        persistence=np.repeat(X[test, :window][:, -1:], horizon, axis=1) if test.sum() else np.repeat(X[val, :window][:, -1:], horizon, axis=1) if val.sum() else np.repeat(X[train, :window][-1:, -1:], horizon, axis=1)
        baseline_mae=mean_absolute_error(truth.ravel(), persistence.ravel())
        horizon_mae=np.mean(np.abs(truth-pred), axis=0).tolist()
        horizon_rmse=np.sqrt(np.mean((truth-pred)**2, axis=0)).tolist()
        metrics={"MAE_by_horizon":horizon_mae,"RMSE_by_horizon":horizon_rmse,
                 "MAE":mae,"RMSE":rmse,"MAPE_percent":mape,
                 "directional_accuracy_percent":direction,"baseline_persistence_MAE":baseline_mae,
                 "shapiro_pvalue":shapiro_p,"ljung_box_pvalue":ljung_box_p,
                 "white_test_pvalue":white_p,"n_test_windows":int(len(truth)),
                 "test_residuals":residual.tolist(),
                 "test_actual_first":truth[0].tolist(),"test_pred_first":pred[0].tolist(),
                 "split":split_note}
    else: metrics={"status":"no_validation_or_test_windows","split":split_note}
    # финальный прогноз от последней даты доступного ряда - после оценки переобучаем на всех выборках
    model.fit(X,Y)
    last=g["temperature_2m"].asfreq("D").dropna().iloc[-window:].values
    if len(last)<window: return model,metrics,None
    # dates=pd.date_range(g.index.max().normalize()+pd.Timedelta(days=1),periods=horizon,freq="D")
    # xpred=np.r_[last,np.sin(2*np.pi*dates.dayofyear/365.25).mean(),
    #             np.cos(2*np.pi*dates.dayofyear/365.25).mean(),dates.month.mean()/12].reshape(1,-1)

    dates = pd.date_range(
        g.index.max().normalize() + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )

    day_of_year = np.asarray(dates.dayofyear, dtype=float)
    months = np.asarray(dates.month, dtype=float)

    xpred = np.r_[
        last,
        np.sin(2 * np.pi * day_of_year / 365.25).mean(),
        np.cos(2 * np.pi * day_of_year / 365.25).mean(),
        months.mean() / 12
    ].reshape(1, -1)
    
    forecast=model.predict(xpred).ravel()
    return model,metrics,pd.Series(forecast,index=dates,name="forecast_temperature")


def train_minirocket_classifier(X, y, meta, random_state=42):
    """Специализированная TS-классификация MiniRocket + RidgeClassifier (sktime)."""
    try:
        from sktime.transformations.panel.rocket import MiniRocketMultivariate
    except ImportError as exc:
        raise ImportError("Для MiniRocket установите зависимости из requirements.txt (sktime).") from exc
    order=np.argsort(pd.to_datetime(meta.date).values)
    X=np.asarray(X)[order]; y=np.asarray(y)[order]
    cut=max(1,int(len(X)*0.8))
    if cut>=len(X) or len(np.unique(y[:cut]))<2:
        raise ValueError("Недостаточно окон для хронологического обучения MiniRocket.")
    rocket=MiniRocketMultivariate(num_kernels=10000, random_state=random_state)
    Xt=rocket.fit_transform(X[:cut]); Xv=rocket.transform(X[cut:])
    clf=RidgeClassifier()
    clf.fit(Xt,y[:cut]); pred=clf.predict(Xv)
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    p,r,f,_=precision_recall_fscore_support(y[cut:],pred,average="macro",zero_division=0)
    pw,rw,fw,_=precision_recall_fscore_support(y[cut:],pred,average="weighted",zero_division=0)
    metrics={"model":"MiniRocketMultivariate + RidgeClassifier", "accuracy":accuracy_score(y[cut:],pred),
             "precision_macro":p,"recall_macro":r,"f1_macro":f,
             "precision_weighted":pw,"recall_weighted":rw,"f1_weighted":fw}
    return rocket,clf,metrics,y[cut:],pred,meta.iloc[order[cut:]].reset_index(drop=True)


def fit_climate_forecaster(daily, cities, window=30, horizon=30, random_state=42):
    """Общая multi-output модель климатической группы на объединённых городских окнах."""
    samples=[]; targets=[]; origins=[]
    for city in cities:
        g=daily[daily.city==city].sort_index()
        Xi,Yi,oi=make_forecast_samples(g,window,horizon)
        if len(Xi):
            samples.append(Xi); targets.append(Yi); origins.extend(oi)
    if not samples:
        raise ValueError("Для климатической группы недостаточно обучающих окон.")
    X=np.concatenate(samples); Y=np.concatenate(targets); years=pd.DatetimeIndex(origins).year
    train=years<=2023; test=years==2025
    if train.sum()<5 or test.sum()==0:
        order=np.argsort(pd.DatetimeIndex(origins).values); X=X[order]; Y=Y[order]
        cut=max(1,int(len(X)*.85)); train=np.arange(len(X))<cut; test=~train
    model=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=1.0,
                              random_state=random_state,n_jobs=-1)
    model.fit(X[train],Y[train])
    if test.sum():
        pred=model.predict(X[test]); truth=Y[test]
        metrics={"MAE":mean_absolute_error(truth.ravel(),pred.ravel()),
                 "RMSE":mean_squared_error(truth.ravel(),pred.ravel())**0.5,
                 "n_test_windows":int(test.sum())}
    else: metrics={"MAE":np.nan,"RMSE":np.nan,"n_test_windows":0}
    model.fit(X,Y)
    routed={}
    for city in cities:
        g=daily[daily.city==city].sort_index()
        vals=g["temperature_2m"].asfreq("D").dropna().iloc[-window:].values
        if len(vals)<window: continue
        dates=pd.date_range(g.index.max().normalize()+pd.Timedelta(days=1),periods=horizon,freq="D")
        doy=dates.dayofyear.to_numpy(dtype=float); months=dates.month.to_numpy(dtype=float)
        xpred=np.r_[vals,np.sin(2*np.pi*doy/365.25).mean(),np.cos(2*np.pi*doy/365.25).mean(),months.mean()/12].reshape(1,-1)
        routed[city]=pd.Series(model.predict(xpred).ravel(),index=dates,name="forecast_temperature")
    return model,metrics,routed
