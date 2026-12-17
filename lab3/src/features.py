
import numpy as np
import pandas as pd
from .config import FEATURES, TARGET, CITY_TO_CLIMATE

def make_window_features(g, window=30):
    """Одна строка на дату: статистики последних окон и календарные признаки."""
    x=g.copy().sort_index()
    idx=x.index
    f=pd.DataFrame(index=idx)
    # после ресемплинга до суток часовой признак константен и неинформативен
    f["month_sin"]=np.sin(2*np.pi*idx.month/12)
    f["month_cos"]=np.cos(2*np.pi*idx.month/12)
    f["dayofweek"]=idx.dayofweek
    f["dayofyear_sin"]=np.sin(2*np.pi*idx.dayofyear/365.25)
    f["dayofyear_cos"]=np.cos(2*np.pi*idx.dayofyear/365.25)
    f["year"]=idx.year
    for c in FEATURES:
        if c not in x: continue
        s=x[c]
        for lag in (1,2,3,7,14,30):
            f[f"{c}_lag{lag}"]=s.shift(lag)
        for w in (7,14,30):
            f[f"{c}_mean{w}"]=s.shift(1).rolling(w,min_periods=max(2,w//2)).mean()
            f[f"{c}_std{w}"]=s.shift(1).rolling(w,min_periods=max(2,w//2)).std()
        f[f"{c}_diff1"]=s.diff()
    f["temp_acceleration"]=x[TARGET].diff().diff()
    # климатическая норма: среднее для дня года, рассчитанное только по доступному ряду
    temp_series=pd.Series(x[TARGET].values,index=idx)
    f["temp_climatology"]=temp_series.groupby(idx.dayofyear).transform(lambda z: z.shift(1).expanding().mean())
    return f

def make_classification_dataset(daily, window=30):
    rows=[]; labels=[]; dates=[]; cities=[]
    for city,g in daily.groupby("city"):
        g=g.sort_index()
        # окна по 30 последовательных суток; признаки агрегируют режим
        for end in range(window, len(g)+1, 7):
            w=g.iloc[end-window:end]
            t=w[TARGET].dropna()
            if len(t)<window*.8: continue
            row={}
            for c in FEATURES:
                if c in w:
                    row[f"{c}_mean"]=w[c].mean()
                    row[f"{c}_std"]=w[c].std()
                    row[f"{c}_min"]=w[c].min()
                    row[f"{c}_max"]=w[c].max()
                if c in ("precipitation","rain","snowfall"):
                    row[f"{c}_wet_days"]=(w[c].fillna(0)>0).sum()
            row["temperature_amplitude"]=t.max()-t.min()
            row["temperature_trend"]=np.polyfit(np.arange(len(t)),t.values,1)[0]
            # лаговые и динамические характеристики внутри окна
            row["temperature_lag1"]=t.iloc[-1]
            row["temperature_lag7"]=t.iloc[-7] if len(t)>=7 else np.nan
            row["temperature_change_1d"]=t.diff().iloc[-1]
            row["temperature_acceleration"]=t.diff().diff().iloc[-1]
            if "surface_pressure" in w and w["surface_pressure"].notna().sum()>=3:
                pressure=w["surface_pressure"].dropna()
                row["pressure_trend"] = np.polyfit(np.arange(len(pressure)), pressure.values, 1)[0]
            else:
                row["pressure_trend"] = np.nan
            # календарные признаки для даты окончания окна
            end_date=w.index[-1]
            row["dayofweek"]=end_date.dayofweek
            row["dayofmonth"]=end_date.day
            row["year"]=end_date.year
            row["month_sin"]=np.sin(2*np.pi*end_date.month/12)
            row["month_cos"]=np.cos(2*np.pi*end_date.month/12)
            doy=end_date.dayofyear
            row["dayofyear_sin"]=np.sin(2*np.pi*doy/365.25)
            row["dayofyear_cos"]=np.cos(2*np.pi*doy/365.25)
            rows.append(row); labels.append(CITY_TO_CLIMATE.get(city,"unknown"))
            dates.append(w.index[-1]); cities.append(city)
    X=pd.DataFrame(rows).replace([np.inf,-np.inf],np.nan)
    return X, np.array(labels), pd.DataFrame({"date":dates,"city":cities})


def make_ts_classification_dataset(daily, window=30):
    """Сырые многомерные окна (объекты, признаки, время) для MiniRocket."""
    channels=[c for c in FEATURES if c in daily.columns]
    X=[]; labels=[]; dates=[]; cities=[]
    for city,g in daily.groupby("city"):
        g=g.sort_index()
        values=g[channels].to_numpy(dtype=float)
        for end in range(window, len(g)+1, 7):
            block=values[end-window:end].T.copy()  # (каналы, время)
            if np.isfinite(block).mean()<0.8:
                continue
            for j in range(block.shape[0]):
                finite=block[j,np.isfinite(block[j])]
                fill=float(np.median(finite)) if len(finite) else 0.0
                block[j,~np.isfinite(block[j])]=fill
            X.append(block); labels.append(CITY_TO_CLIMATE.get(city,"unknown"))
            dates.append(g.index[end-1]); cities.append(city)
    return np.asarray(X,dtype=np.float32), np.asarray(labels), pd.DataFrame({"date":dates,"city":cities}), channels
