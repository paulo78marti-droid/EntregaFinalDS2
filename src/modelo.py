"""
ETAPA 5 · MODELO, MÉTRICAS Y GRÁFICOS (scikit-learn)

Pregunta: dado lo que se sabe hasta el mes anterior, ¿el próximo mes será de
precipitación BAJA, MEDIA o ALTA para su región?

Pasos:
    1. Lee el dataset mensual desde la base SQLite (data/clima.db).
    2. Separa en el tiempo: entrena con 1992-2018 y evalúa con 2019-2025.
       Nunca se mezclan años: el modelo no puede "ver el futuro".
    3. Crea la clase objetivo con los terciles de lluvia de CADA región, calculados
       solo con los años de entrenamiento (50 mm es mucho en Cuyo y poco en el NEA).
    4. Pipeline: ColumnTransformer (región -> OneHot; numéricas -> imputación +
       escalado) + Random Forest. Todo el preprocesamiento queda dentro del pipeline,
       así se ajusta solo con datos de entrenamiento (sin fuga de datos).
    5. GridSearchCV con TimeSeriesSplit (validación que respeta el orden temporal),
       optimizando F1 macro (las tres clases pesan lo mismo).
    6. Evalúa contra una línea de base climatológica: "predecir siempre la clase más
       frecuente de esa región en ese mes". Si el modelo no la supera, solo aprendió
       el calendario.
    7. Exporta métricas, gráficos, el modelo (.joblib) y las predicciones a la base.
"""
import json
import logging

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # genera los gráficos como archivos, sin abrir ventanas
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CARPETA_REPORTES, Config

log = logging.getLogger(__name__)

CLASES = ["baja", "media", "alta"]
VARIABLE_CATEGORICA = ["region"]
VARIABLES_NUMERICAS = [
    "lluvia_mes_anterior",
    "lluvia_prom_3_meses",
    "lluvia_mismo_mes_anio_anterior",
    "temp_media_mes_anterior",
    "mes_sin",
    "mes_cos",
]
# Grilla acotada a árboles poco profundos y hojas con muchas observaciones: con
# ~2.000 filas, árboles sin límite memorizan el entrenamiento (sobreajuste).
GRILLA_HIPERPARAMETROS = {
    "modelo__n_estimators": [200, 400],
    "modelo__max_depth": [3, 5, 8],
    "modelo__min_samples_leaf": [10, 25, 50],
}
MESES = "Ene Feb Mar Abr May Jun Jul Ago Sep Oct Nov Dic".split()


# --------------------------------------------------------------------------
# 1-3 · Datos, partición temporal y clase objetivo
# --------------------------------------------------------------------------
def separar_train_test(datos: pd.DataFrame, anio_inicio_test: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partición temporal. Se ordena por fecha para que TimeSeriesSplit funcione bien."""
    datos = datos.sort_values(["fecha_mes", "region"]).reset_index(drop=True)
    train = datos[datos["anio"] < anio_inicio_test].reset_index(drop=True)
    test = datos[datos["anio"] >= anio_inicio_test].reset_index(drop=True)
    log.info("Train: %d filas (%d-%d) | Test: %d filas (%d-%d)",
             len(train), train["anio"].min(), train["anio"].max(),
             len(test), test["anio"].min(), test["anio"].max())
    return train, test


def calcular_cortes_terciles(train: pd.DataFrame) -> pd.DataFrame:
    """Límites baja/media/alta de cada región, calculados SOLO con datos de entrenamiento."""
    cortes = (train.groupby("region")["precipitacion_mm"]
              .quantile([1 / 3, 2 / 3]).unstack()
              .rename(columns={1 / 3: "corte_baja_media", 2 / 3: "corte_media_alta"}))
    return cortes.round(1)


def asignar_clase(datos: pd.DataFrame, cortes: pd.DataFrame) -> pd.Series:
    """Clasifica la lluvia de cada mes como baja / media / alta según los cortes de su región."""
    lim = cortes.loc[datos["region"]].reset_index(drop=True)
    lluvia = datos["precipitacion_mm"].reset_index(drop=True)
    clase = np.where(lluvia <= lim["corte_baja_media"], "baja",
                     np.where(lluvia <= lim["corte_media_alta"], "media", "alta"))
    return pd.Series(clase, name="clase")


# --------------------------------------------------------------------------
# 4-5 · Pipeline y búsqueda de hiperparámetros
# --------------------------------------------------------------------------
def construir_pipeline(random_state: int) -> Pipeline:
    preprocesamiento = ColumnTransformer([
        ("categorica", OneHotEncoder(handle_unknown="ignore"), VARIABLE_CATEGORICA),
        ("numericas", Pipeline([("imputar", SimpleImputer(strategy="median")),
                                ("escalar", StandardScaler())]), VARIABLES_NUMERICAS),
    ])
    modelo = RandomForestClassifier(class_weight="balanced", random_state=random_state, n_jobs=-1)
    return Pipeline([("preprocesamiento", preprocesamiento), ("modelo", modelo)])


def entrenar(x_train: pd.DataFrame, y_train: pd.Series, random_state: int) -> GridSearchCV:
    busqueda = GridSearchCV(
        construir_pipeline(random_state),
        GRILLA_HIPERPARAMETROS,
        cv=TimeSeriesSplit(n_splits=5),   # cada pliegue valida con años posteriores a los de entrenamiento
        scoring="f1_macro",
        return_train_score=True,
        n_jobs=-1,
    )
    busqueda.fit(x_train, y_train)
    log.info("Mejores hiperparámetros: %s", _sin_prefijo(busqueda.best_params_))
    log.info("F1 macro en validación cruzada: %.3f", busqueda.best_score_)
    return busqueda


def _sin_prefijo(parametros: dict) -> dict:
    return {k.replace("modelo__", ""): v for k, v in parametros.items()}


# --------------------------------------------------------------------------
# 6 · Evaluación
# --------------------------------------------------------------------------
def linea_de_base_climatologica(train: pd.DataFrame, y_train: pd.Series, test: pd.DataFrame) -> np.ndarray:
    """Predice para cada mes de test la clase más frecuente de esa región y ese mes en train."""
    moda = (pd.DataFrame({"region": train["region"], "mes": train["mes"], "clase": y_train})
            .groupby(["region", "mes"])["clase"].agg(lambda s: s.mode().iloc[0]))
    return moda.loc[list(zip(test["region"], test["mes"]))].to_numpy()


def evaluar(busqueda: GridSearchCV, x_train, y_train, x_test, y_test, prediccion_base) -> dict:
    modelo = busqueda.best_estimator_
    pred_train, pred_test = modelo.predict(x_train), modelo.predict(x_test)

    f1_train = f1_score(y_train, pred_train, average="macro")
    f1_test = f1_score(y_test, pred_test, average="macro")
    metricas = {
        "modelo": "RandomForestClassifier",
        "mejores_hiperparametros": _sin_prefijo(busqueda.best_params_),
        "f1_macro_validacion_cruzada": round(busqueda.best_score_, 3),
        "train": {"accuracy": round(accuracy_score(y_train, pred_train), 3),
                  "f1_macro": round(f1_train, 3)},
        "test": {"accuracy": round(accuracy_score(y_test, pred_test), 3),
                 "f1_macro": round(f1_test, 3),
                 "por_clase": {c: {k: round(v, 3) for k, v in valores.items()}
                               for c, valores in classification_report(
                                   y_test, pred_test, labels=CLASES, output_dict=True,
                                   zero_division=0).items() if c in CLASES}},
        "linea_de_base_climatologica_test": {
            "accuracy": round(accuracy_score(y_test, prediccion_base), 3),
            "f1_macro": round(f1_score(y_test, prediccion_base, average="macro"), 3)},
        "brecha_f1_train_test": round(f1_train - f1_test, 3),
        "importancia_variables": _importancias(modelo),
    }
    return metricas


def _importancias(modelo: Pipeline) -> dict:
    nombres = modelo.named_steps["preprocesamiento"].get_feature_names_out()
    valores = modelo.named_steps["modelo"].feature_importances_
    orden = np.argsort(valores)[::-1]
    return {nombres[i].split("__")[1]: round(float(valores[i]), 3) for i in orden}


def informar(metricas: dict) -> None:
    t, b = metricas["test"], metricas["linea_de_base_climatologica_test"]
    log.info("Test 2019-2025 · modelo:         accuracy %.3f | F1 macro %.3f", t["accuracy"], t["f1_macro"])
    log.info("Test 2019-2025 · línea de base:  accuracy %.3f | F1 macro %.3f", b["accuracy"], b["f1_macro"])
    log.info("Train F1 %.3f vs Test F1 %.3f -> brecha %.3f",
             metricas["train"]["f1_macro"], t["f1_macro"], metricas["brecha_f1_train_test"])
    top = list(metricas["importancia_variables"].items())[:4]
    log.info("Variables más importantes: %s", ", ".join(f"{k} ({v})" for k, v in top))


# --------------------------------------------------------------------------
# 7 · Gráficos
# --------------------------------------------------------------------------
def _heatmap(tabla: pd.DataFrame, titulo: str, etiqueta: str, archivo: str, formato: str, cmap: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    imagen = ax.imshow(tabla.to_numpy(), cmap=cmap, aspect="auto")
    ax.set_xticks(range(12), MESES)
    ax.set_yticks(range(len(tabla)), tabla.index)
    for i in range(tabla.shape[0]):
        for j in range(tabla.shape[1]):
            valor = tabla.iat[i, j]
            ax.text(j, i, format(valor, formato), ha="center", va="center", fontsize=8,
                    color="white" if valor > np.nanmax(tabla.to_numpy()) * 0.6 else "black")
    fig.colorbar(imagen, ax=ax, label=etiqueta)
    ax.set_title(titulo, loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(CARPETA_REPORTES / archivo, dpi=130)
    plt.close(fig)


def graficar(train: pd.DataFrame, test: pd.DataFrame, y_test, pred_test, prob_alta) -> None:
    # 1) Descriptivo: ¿cuántos mm llueven en promedio cada mes en cada región?
    #    Se divide por el total anual para comparar regiones muy secas y muy húmedas.
    clim = train.pivot_table(index="region", columns="mes", values="precipitacion_mm", aggfunc="mean")
    clim = clim.div(clim.sum(axis=1), axis=0) * 100
    _heatmap(clim, "Climatología 1992-2018: % de la lluvia anual que cae en cada mes",
             "% del total anual", "1_climatologia_region_mes.png", ".0f", "Blues")

    # 2) Matriz de confusión del modelo en test
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred_test, labels=CLASES),
                           display_labels=CLASES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriz de confusión · test 2019-2025", loc="left")
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    fig.tight_layout()
    fig.savefig(CARPETA_REPORTES / "2_matriz_confusion.png", dpi=130)
    plt.close(fig)

    # 3) Respuesta del proyecto: probabilidad de mes "alto" según el modelo
    prob = (pd.DataFrame({"region": test["region"], "mes": test["mes"], "p": prob_alta})
            .pivot_table(index="region", columns="mes", values="p", aggfunc="mean") * 100)
    _heatmap(prob, "Probabilidad de que el mes sea de lluvia ALTA (modelo, test 2019-2025)",
             "% de probabilidad", "3_probabilidad_mes_lluvioso.png", ".0f", "YlGnBu")
    log.info("Gráficos guardados en reports/ (1_climatologia, 2_matriz_confusion, 3_probabilidad)")


# --------------------------------------------------------------------------
# Ejecución completa de la etapa
# --------------------------------------------------------------------------
def ejecutar_modelo(datos: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Entrena, evalúa y exporta resultados. Devuelve las predicciones del período de test."""
    if datos.empty:
        raise ValueError("La base no tiene datos. Primero corré: python main.py etl")
    CARPETA_REPORTES.mkdir(parents=True, exist_ok=True)

    train, test = separar_train_test(datos, cfg.anio_inicio_test)
    cortes = calcular_cortes_terciles(train)
    y_train, y_test = asignar_clase(train, cortes), asignar_clase(test, cortes)
    log.info("Clases en test: %s", y_test.value_counts().to_dict())

    columnas = VARIABLE_CATEGORICA + VARIABLES_NUMERICAS
    x_train, x_test = train[columnas], test[columnas]

    busqueda = entrenar(x_train, y_train, cfg.random_state)
    prediccion_base = linea_de_base_climatologica(train, y_train, test)
    metricas = evaluar(busqueda, x_train, y_train, x_test, y_test, prediccion_base)
    metricas["cortes_terciles_mm"] = cortes.to_dict(orient="index")
    informar(metricas)

    modelo = busqueda.best_estimator_
    pred_test = modelo.predict(x_test)
    probabilidades = pd.DataFrame(modelo.predict_proba(x_test), columns=modelo.classes_)
    graficar(train, test, y_test, pred_test, probabilidades["alta"].to_numpy())

    (CARPETA_REPORTES / "metricas.json").write_text(
        json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    joblib.dump({"pipeline": modelo, "cortes_terciles_mm": cortes,
                 "variables": columnas}, CARPETA_REPORTES / "modelo_lluvia.joblib")
    log.info("Métricas en reports/metricas.json y modelo en reports/modelo_lluvia.joblib")

    return pd.DataFrame({
        "region": test["region"], "anio": test["anio"], "mes": test["mes"],
        "clase_real": y_test, "clase_predicha": pred_test,
        "prob_baja": probabilidades["baja"].round(3), "prob_media": probabilidades["media"].round(3),
        "prob_alta": probabilidades["alta"].round(3),
    })
