
from pathlib import Path
import re
import numpy as np
import pandas as pd
from .config import FEATURES, FREQ

DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")

def city_from_filename(path):
    name = Path(path).stem
    # удаляем суффикс диапазона дат, если он есть
    return re.sub(r"_\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}$", "", name)

def load_all(data_dir="data/raw"):
    paths = sorted(Path(data_dir).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"В {data_dir} нет parquet-файлов. Добавьте файлы вида Город_ГГГГ-ММ-ДД_ГГГГ-ММ-ДД.parquet")
    frames = []
    for path in paths:
        df = pd.read_parquet(path)
        # Open-Meteo выгрузки могут хранить время как индекс или колонку
        if not isinstance(df.index, pd.DatetimeIndex):
            candidates = [c for c in df.columns if str(c).lower() in ("time", "date", "datetime", "timestamp")]
            if candidates:
                df = df.set_index(candidates[0])
            else:
                # попытка распознать первый столбец как дату
                parsed = pd.to_datetime(df.iloc[:, 0], errors="coerce")
                if parsed.notna().mean() > .8:
                    df = df.set_index(df.columns[0])
                else:
                    raise ValueError(f"Не найден временной индекс в {path.name}")
        df.index = pd.to_datetime(df.index, errors="coerce")
        df = df.loc[~df.index.isna()].sort_index()
        df = df[~df.index.duplicated(keep="first")]
        df.columns = [str(c).strip() for c in df.columns]
        for col in FEATURES:
            if col not in df.columns:
                df[col] = np.nan
        df = df[FEATURES].apply(pd.to_numeric, errors="coerce")
        df["city"] = city_from_filename(path)
        df["source_file"] = path.name
        frames.append(df)
    raw = pd.concat(frames).sort_index()
    # объединяем фрагменты одного города, удаляем пересекающиеся записи
    raw = raw.reset_index(names="timestamp")
    raw = raw.sort_values(["city", "timestamp"]).drop_duplicates(["city", "timestamp"], keep="last")
    return raw.set_index("timestamp").sort_index()

def to_daily(raw):
    out = []
    for city, g in raw.groupby("city"):
        x = g[FEATURES].sort_index()
        daily = pd.DataFrame(index=x.resample(FREQ).mean().index)
        # средние для непрерывных метеопараметров; осадки - сумма
        for c in FEATURES:
            if c in ("precipitation", "rain", "snowfall"):
                daily[c] = x[c].resample(FREQ).sum(min_count=1)
            elif c == "weathercode":
                daily[c] = x[c].resample(FREQ).agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
            else:
                daily[c] = x[c].resample(FREQ).mean()
        daily["city"] = city
        out.append(daily)
    return pd.concat(out).sort_index()

def clean_daily(daily):
    result=[]
    for city, g in daily.groupby("city"):
        g=g.copy()
        # ограниченная интерполяция только коротких разрывов; длинные пробелы сохраняются
        numeric=[c for c in FEATURES if c != "weathercode"]
        g[numeric]=g[numeric].interpolate(method="time", limit=2, limit_direction="both")
        # категориальный код погоды не интерполируем
        g["weathercode"]=g["weathercode"].ffill(limit=1)
        result.append(g)
    return pd.concat(result).sort_index()
