from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from .data import load_all,to_daily,clean_daily
from .eda import run_eda
from .features import make_classification_dataset, make_ts_classification_dataset
from .models import train_ts_classifier, train_minirocket_classifier, fit_city_forecaster, fit_climate_forecaster
from .config import CITY_TO_CLIMATE,WINDOW_DAYS,HORIZON_DAYS

def run_all(data_dir="data/raw",report_dir="reports"):
    Path(report_dir).mkdir(exist_ok=True,parents=True)
    raw=load_all(data_dir)
    daily=clean_daily(to_daily(raw))
    daily.to_parquet(Path(report_dir)/"daily_cleaned.parquet")
    print("Данные по городам:")
    print(daily.groupby("city").agg(start=("city",lambda x:x.index.min()),end=("city",lambda x:x.index.max()),days=("city","size")))
    print("\nEDA...")
    summary,adf=run_eda(daily,report_dir)
    print("\nКлассификация климатических групп...")
    X,y,meta=make_classification_dataset(daily,WINDOW_DAYS)
    if len(X) and len(np.unique(y))>=2:
        clf,cm,ytrue,ypred,meta_test,importance=train_ts_classifier(X,y,meta)
        pd.DataFrame([cm]).to_csv(Path(report_dir)/"classification_metrics.csv",index=False)
        pd.DataFrame(confusion_matrix(ytrue,ypred,labels=clf[-1].classes_),
                     index=clf[-1].classes_,columns=clf[-1].classes_).to_csv(Path(report_dir)/"confusion_matrix.csv")
        importance.to_csv(Path(report_dir)/"classification_permutation_importance.csv")
        # основная специализированная TS-модель. ExtraTrees выше сохраняется как baseline
        try:
            X_ts,y_ts,meta_ts,channels=make_ts_classification_dataset(daily,WINDOW_DAYS)
            rocket,rocket_clf,rocket_metrics,rocket_true,rocket_pred,rocket_meta=train_minirocket_classifier(X_ts,y_ts,meta_ts)
            pd.DataFrame([rocket_metrics]).to_csv(Path(report_dir)/"minirocket_classification_metrics.csv",index=False)
            pd.DataFrame(confusion_matrix(rocket_true,rocket_pred),index=rocket_clf.classes_,columns=rocket_clf.classes_).to_csv(Path(report_dir)/"minirocket_confusion_matrix.csv")
        except (ImportError, ValueError) as exc:
            (Path(report_dir)/"minirocket_status.txt").write_text(str(exc),encoding="utf-8")
        # качество классификации по сезонам и календарным периодам
        cls_eval=meta_test.copy(); cls_eval["y_true"]=ytrue; cls_eval["y_pred"]=ypred
        cls_eval["month"]=pd.to_datetime(cls_eval["date"]).dt.month
        season_map={12:"Зима",1:"Зима",2:"Зима",3:"Весна",4:"Весна",5:"Весна",6:"Лето",7:"Лето",8:"Лето",9:"Осень",10:"Осень",11:"Осень"}
        cls_eval["season"]=cls_eval["month"].map(season_map)
        from sklearn.metrics import accuracy_score, f1_score
        seasonal_cls=cls_eval.groupby("season").apply(lambda z: pd.Series({"n":len(z),"accuracy":accuracy_score(z.y_true,z.y_pred),"f1_macro":f1_score(z.y_true,z.y_pred,average="macro",zero_division=0)}))
        seasonal_cls.to_csv(Path(report_dir)/"classification_metrics_by_season.csv")
        cls_eval.groupby(["city", "month"]).apply(lambda z: pd.Series({"n":len(z),"accuracy":accuracy_score(z.y_true,z.y_pred)})).to_csv(Path(report_dir)/"classification_errors_by_city_month.csv")
        cls_eval.groupby(pd.to_datetime(cls_eval["date"]).dt.year).apply(lambda z: pd.Series({"n":len(z),"accuracy":accuracy_score(z.y_true,z.y_pred)})).to_csv(Path(report_dir)/"classification_metrics_by_year.csv")
        disp=ConfusionMatrixDisplay.from_predictions(ytrue,ypred,xticks_rotation=30)
        disp.figure_.tight_layout(); disp.figure_.savefig(Path(report_dir)/"confusion_matrix.png",dpi=140); plt.close(disp.figure_)
        # PCA - только визуализация оконных агрегатов
        Xi=SimpleImputer(strategy="median").fit_transform(X)
        Z=PCA(n_components=2).fit_transform(StandardScaler().fit_transform(Xi))
        pca_df=pd.DataFrame({"PC1":Z[:,0],"PC2":Z[:,1],"climate":y})
        ax=pca_df.groupby("climate").apply(lambda z: plt.scatter(z.PC1,z.PC2,label=z.climate.iloc[0]))
        plt.legend(); plt.title("PCA оконных климатических признаков"); plt.tight_layout()
        plt.savefig(Path(report_dir)/"pca_climate_windows.png",dpi=140); plt.close()
    else:
        print("Классификация пропущена: недостаточно окон/классов. Проверьте полноту файлов.")
    print("\nПрогнозирование по городам...")
    forecast_metrics=[]; forecasts={}; horizon_rows=[]; residual_rows=[]; test_curve_rows=[]
    for city,g in daily.groupby("city"):
        model,metrics,forecast=fit_city_forecaster(g,WINDOW_DAYS,HORIZON_DAYS)
        if isinstance(metrics.get("test_residuals"), list):
            residual_rows.extend({"city":city,"error":e} for e in metrics["test_residuals"])
            for day,(actual_value,pred_value) in enumerate(zip(metrics.get("test_actual_first",[]),metrics.get("test_pred_first",[])),start=1):
                test_curve_rows.append({"city":city,"horizon_day":day,"actual":actual_value,"predicted":pred_value})
        metrics["city"]=city; forecast_metrics.append(metrics)
        if isinstance(metrics.get("MAE_by_horizon"), list):
            for h,(h_mae,h_rmse) in enumerate(zip(metrics["MAE_by_horizon"],metrics["RMSE_by_horizon"]),start=1):
                horizon_rows.append({"city":city,"horizon_day":h,"MAE":h_mae,"RMSE":h_rmse})
        if forecast is not None:
            forecasts[city]=forecast
            fig,ax=plt.subplots(figsize=(12,4))
            hist=g.temperature_2m.dropna().iloc[-120:]
            ax.plot(hist.index,hist.values,label="История")
            ax.plot(forecast.index,forecast.values,label="Прогноз 30 дней",marker="o")
            ax.set_title(f"{city}: прогноз температуры"); ax.set_ylabel("°C"); ax.legend(); ax.grid(alpha=.2)
            fig.tight_layout(); fig.savefig(Path(report_dir)/f"{city}_forecast_30d.png",dpi=140); plt.close(fig)
    forecast_df=pd.DataFrame(forecast_metrics)
    forecast_df.drop(columns=[c for c in ["MAE_by_horizon","RMSE_by_horizon","test_residuals","test_actual_first","test_pred_first"] if c in forecast_df], errors="ignore").to_csv(Path(report_dir)/"forecast_metrics_by_city.csv",index=False)
    if residual_rows:
        residual_df=pd.DataFrame(residual_rows)
        residual_df.to_csv(Path(report_dir)/"forecast_test_residuals.csv",index=False)
        fig,ax=plt.subplots(figsize=(10,4)); residual_df.boxplot(column="error",by="city",ax=ax,rot=25)
        ax.set_title("Распределение ошибок прогноза по городам"); ax.set_xlabel("Город"); ax.set_ylabel("Ошибка, °C")
        fig.suptitle(""); fig.tight_layout(); fig.savefig(Path(report_dir)/"forecast_errors_boxplot.png",dpi=130); plt.close(fig)
    if test_curve_rows:
        test_curve=pd.DataFrame(test_curve_rows); test_curve.to_csv(Path(report_dir)/"forecast_test_first_window.csv",index=False)
        fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True)
        for ax,(city,z) in zip(axes.ravel(),test_curve.groupby("city")):
            ax.plot(z.horizon_day,z.actual,label="Факт"); ax.plot(z.horizon_day,z.predicted,label="Прогноз")
            ax.set_title(city); ax.set_ylabel("Температура, °C"); ax.grid(alpha=.2); ax.legend()
        fig.tight_layout(); fig.savefig(Path(report_dir)/"forecast_test_actual_vs_predicted.png",dpi=130); plt.close(fig)
    if horizon_rows:
        horizon_df=pd.DataFrame(horizon_rows)
        horizon_df.to_csv(Path(report_dir)/"forecast_metrics_by_horizon.csv",index=False)
        fig,ax=plt.subplots(figsize=(10,4))
        for city,z in horizon_df.groupby("city"):
            ax.plot(z.horizon_day,z.MAE,label=city)
        ax.set(xlabel="День горизонта",ylabel="MAE, °C",title="Ошибка прогноза в зависимости от горизонта")
        ax.legend(ncol=3); ax.grid(alpha=.25); fig.tight_layout()
        fig.savefig(Path(report_dir)/"forecast_mae_by_horizon.png",dpi=130); plt.close(fig)
    # двухэтапная маршрутизация: последний 30-дневный фрагмент -> климатический класс
    # -> общая прогнозная модель соответствующей климатической группы
    if len(X) and "clf" in locals():
        routing_rows=[]; routed_forecasts={}
        last_rows=[]
        for city in daily.city.unique():
            candidates=meta.index[meta.city==city]
            if len(candidates):
                idx=candidates[-1]
                predicted_climate=str(clf.predict(X.iloc[[idx]])[0])
                routing_rows.append({"city":city,"predicted_climate":predicted_climate,
                                     "reference_climate":CITY_TO_CLIMATE.get(city),
                                     "classification_correct":predicted_climate==CITY_TO_CLIMATE.get(city)})
                last_rows.append((city,predicted_climate))
        for climate in sorted(set(CITY_TO_CLIMATE.values())):
            member_cities=[c for c,label in CITY_TO_CLIMATE.items() if label==climate]
            try:
                climate_model,climate_metrics,group_forecasts=fit_climate_forecaster(daily,member_cities,WINDOW_DAYS,HORIZON_DAYS)
                pd.DataFrame([{ "climate":climate, **climate_metrics }]).to_csv(Path(report_dir)/f"forecast_metrics_climate_{climate}.csv",index=False)
                for city,predicted_climate in last_rows:
                    if predicted_climate==climate and city in group_forecasts:
                        routed_forecasts[city]=group_forecasts[city]
            except ValueError as exc:
                (Path(report_dir)/f"forecast_climate_{climate}_status.txt").write_text(str(exc),encoding="utf-8")
        pd.DataFrame(routing_rows).to_csv(Path(report_dir)/"classification_forecast_routing.csv",index=False)
        if routed_forecasts:
            pd.concat(routed_forecasts,axis=1).to_csv(Path(report_dir)/"routed_forecasts_next_30_days.csv")

    # итоговая таблица по всем городам
    if forecast_metrics:
        pd.DataFrame(forecast_metrics).drop(columns=[c for c in ["MAE_by_horizon","RMSE_by_horizon","test_residuals","test_actual_first","test_pred_first"] if c in pd.DataFrame(forecast_metrics)], errors="ignore").to_csv(Path(report_dir)/"final_experiment_summary.csv",index=False)
    if forecasts:
        pd.concat(forecasts,axis=1).to_csv(Path(report_dir)/"forecasts_next_30_days.csv")
    print("\nГотово. Результаты сохранены в",report_dir)
    return daily,summary,adf,pd.DataFrame(forecast_metrics)

if __name__=="__main__":
    run_all()
