
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from scipy.stats import shapiro, probplot

def run_eda(daily, report_dir="reports"):
    from pathlib import Path
    Path(report_dir).mkdir(exist_ok=True,parents=True)
    numeric=daily.select_dtypes(include="number").columns.tolist()
    summary=[]; adf_rows=[]
    for city,g in daily.groupby("city"):
        g=g.sort_index()
        # пропуски и описательная статистика
        miss=(g[numeric].isna().mean()*100).rename("missing_percent")
        miss.to_csv(Path(report_dir)/f"{city}_missingness.csv")
        g[numeric].describe().to_csv(Path(report_dir)/f"{city}_describe.csv")
        # временные ряды, распределения и Q-Q plots
        fig,axs=plt.subplots(len(numeric),1,figsize=(14,2.5*len(numeric)),sharex=True)
        for ax,c in zip(np.atleast_1d(axs),numeric):
            ax.plot(g.index,g[c],lw=.6); ax.set_title(f"{city}: {c}"); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(Path(report_dir)/f"{city}_timeseries.png",dpi=130); plt.close(fig)
        for c in numeric:
            s=g[c].dropna()
            if len(s)>20:
                fig,axs=plt.subplots(1,2,figsize=(10,3))
                sns.histplot(s,kde=True,ax=axs[0]); axs[0].set_title(f"{city}: {c} distribution")
                probplot(s,dist="norm",plot=axs[1]); axs[1].set_title("Q-Q plot")
                fig.tight_layout(); fig.savefig(Path(report_dir)/f"{city}_{c}_distribution.png",dpi=110); plt.close(fig)
        temp=g["temperature_2m"].dropna()
        if len(temp)>30:
            adf=adfuller(temp,autolag="AIC")
            adf_rows.append({"city":city,"adf_stat":adf[0],"p_value":adf[1],
                             "stationary_at_5pct":adf[1]<.05,
                             "adf_first_difference_p":adfuller(temp.diff().dropna(),autolag="AIC")[1]})
        # Box-plots по каждому признаку: помогают увидеть разброс и потенциальные выбросы
        for c in numeric:
            fig, ax = plt.subplots(figsize=(8, 3))
            sns.boxplot(x=g[c], ax=ax)
            ax.set_title(f"{city}: box-plot признака {c}")
            fig.tight_layout(); fig.savefig(Path(report_dir)/f"{city}_{c}_boxplot.png", dpi=110); plt.close(fig)
        # Сезонные профили (DJF/MAM/JJA/SON); зима объединяет декабрь предыдущего года
        season_map={12:"Зима",1:"Зима",2:"Зима",3:"Весна",4:"Весна",5:"Весна",
                    6:"Лето",7:"Лето",8:"Лето",9:"Осень",10:"Осень",11:"Осень"}
        seasonal=g.assign(season=g.index.month.map(season_map)).groupby("season")["temperature_2m"].agg(["mean","std","min","max"])
        seasonal.to_csv(Path(report_dir)/f"{city}_seasonal_temperature.csv")
        fig, ax=plt.subplots(figsize=(7,3)); sns.boxplot(data=g.assign(season=g.index.month.map(season_map)), x="season", y="temperature_2m", order=["Зима","Весна","Лето","Осень"], ax=ax)
        ax.set_title(f"{city}: сезонное распределение температуры"); fig.tight_layout()
        fig.savefig(Path(report_dir)/f"{city}_seasonal_boxplot.png", dpi=120); plt.close(fig)
        # доля пропусков по месяцам - простая диагностика временной структуры пропусков
        g[numeric].isna().groupby(g.index.month).mean().mul(100).to_csv(Path(report_dir)/f"{city}_missingness_by_month.csv")
        monthly=g.groupby(g.index.month)["temperature_2m"].mean()
        summary.append({"city":city,"mean_temp":g.temperature_2m.mean(),
                        "annual_precipitation_mean":g.precipitation.resample("YE").sum().mean(),
                        "missing_temp_percent":g.temperature_2m.isna().mean()*100})
        monthly.plot(title=f"Среднемесячная температура — {city}",marker="o")
        plt.ylabel("°C"); plt.grid(alpha=.25); plt.tight_layout()
        plt.savefig(Path(report_dir)/f"{city}_monthly_profile.png",dpi=130); plt.close()
        # корреляции
        fig,ax=plt.subplots(figsize=(9,7)); sns.heatmap(g[numeric].corr(),annot=True,fmt=".2f",cmap="coolwarm",center=0,ax=ax)
        fig.tight_layout(); fig.savefig(Path(report_dir)/f"{city}_correlation.png",dpi=130); plt.close(fig)
    pd.DataFrame(adf_rows).to_csv(Path(report_dir)/"adf_stationarity.csv",index=False)
    pd.DataFrame(summary).to_csv(Path(report_dir)/"cross_city_summary.csv",index=False)
    # межгородские сравнения
    fig,ax=plt.subplots(figsize=(12,5)); sns.boxplot(data=daily.reset_index(),x="city",y="temperature_2m",ax=ax)
    ax.tick_params(axis="x",rotation=25); fig.tight_layout(); fig.savefig(Path(report_dir)/"cross_city_temperature_boxplot.png",dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5)); sns.boxplot(data=daily.reset_index(),x="city",y="precipitation",ax=ax)
    ax.tick_params(axis="x",rotation=25); fig.tight_layout(); fig.savefig(Path(report_dir)/"cross_city_precipitation_boxplot.png",dpi=140); plt.close(fig)
    return pd.DataFrame(summary),pd.DataFrame(adf_rows)
