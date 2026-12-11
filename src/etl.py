"""
ETAPAS 2 y 3 · ETL: LIMPIEZA (Polars) Y AGREGACIÓN MENSUAL POR REGIÓN (DuckDB)

Etapa 2 · Limpieza con Polars
    Los JSON de la API traen listas en paralelo: una lista de fechas y una lista
    de valores por cada variable. Acá se "aplanan" a una tabla con una fila por
    ciudad y día, se renombran las columnas, se fijan los tipos de datos y se
    controla la calidad (duplicados, nulos y valores imposibles).
    Resultado: data/clima_diario.parquet. Parquet es un formato columnar y
    comprimido: ocupa menos y se lee mucho más rápido que un CSV.

Etapa 3 · Agregación con DuckDB
    DuckDB consulta el Parquet directamente con SQL (sql/mensual_por_region.sql):
    suma la lluvia de cada mes por ciudad, promedia las ciudades de cada región y
    calcula las variables del modelo con funciones de ventana (LAG, AVG OVER).
    Además ejecuta consultas descriptivas (sql/consultas_descriptivas.sql) que
    responden la pregunta del proyecto con estadística simple.
"""
import json
import logging
from pathlib import Path

import duckdb
import polars as pl

from src.config import CARPETA_RAW, CARPETA_REPORTES, RAIZ

log = logging.getLogger(__name__)

ARCHIVO_DIARIO = RAIZ / "data" / "clima_diario.parquet"
CARPETA_SQL = RAIZ / "sql"

# Nombres de la API -> nombres en español y con unidad, más fáciles de leer
NOMBRES_COLUMNAS = {
    "time": "fecha",
    "precipitation_sum": "precipitacion_mm",
    "temperature_2m_max": "temp_max_c",
    "temperature_2m_min": "temp_min_c",
    "et0_fao_evapotranspiration": "et0_mm",
}


class ErrorETL(Exception):
    """Error del ETL con un mensaje claro para el usuario."""


# --------------------------------------------------------------------------
# ETAPA 2 · LIMPIEZA CON POLARS
# --------------------------------------------------------------------------
def leer_json_crudos() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Lee los JSON de data/raw. Devuelve (datos diarios, datos de cada ciudad)."""
    archivos = sorted(CARPETA_RAW.glob("*.json"))
    if not archivos:
        raise ErrorETL("No hay archivos en data/raw. Primero corré: python main.py ingesta")

    tablas_diarias, ciudades = [], []
    for archivo in archivos:
        try:
            contenido = json.loads(archivo.read_text(encoding="utf-8"))
            ciudad, respuesta = contenido["ciudad"], contenido["respuesta_api"]
        except (json.JSONDecodeError, KeyError) as error:
            raise ErrorETL(f"{archivo.name} no tiene el formato esperado ({error}). "
                           "Borralo y volvé a correr la ingesta.") from error

        # El bloque 'daily' es un diccionario de listas: Polars lo convierte en tabla
        tabla = pl.DataFrame(respuesta["daily"]).with_columns(
            pl.lit(ciudad["codigo"]).alias("codigo"))
        tablas_diarias.append(tabla)
        ciudades.append({**ciudad, "elevacion_m": respuesta.get("elevation")})

    diario = pl.concat(tablas_diarias, how="vertical_relaxed")
    log.info("Leídos %d archivos: %s filas diarias", len(archivos), f"{diario.height:,}")
    return diario, pl.DataFrame(ciudades)


def limpiar_datos_diarios(diario: pl.DataFrame) -> pl.DataFrame:
    """Renombra, tipa y controla la calidad de los datos diarios."""
    filas_iniciales = diario.height

    # 1) Nombres claros y tipos correctos (fecha como Date, medidas como Float32:
    #    alcanza la precisión y ocupa la mitad de memoria que Float64)
    diario = (
        diario.rename(NOMBRES_COLUMNAS)
        .with_columns(
            pl.col("fecha").str.to_date("%Y-%m-%d"),
            pl.col("codigo").cast(pl.Categorical),
            pl.col("precipitacion_mm", "temp_max_c", "temp_min_c", "et0_mm").cast(pl.Float32),
        )
        .select("codigo", "fecha", "precipitacion_mm", "temp_max_c", "temp_min_c", "et0_mm")
    )

    # 2) Duplicados: una ciudad no puede tener dos registros del mismo día
    diario = diario.unique(subset=["codigo", "fecha"], keep="first")
    duplicados = filas_iniciales - diario.height

    # 3) Valores imposibles -> nulo (no se puede "corregir" un dato inválido)
    imposibles = diario.filter(
        (pl.col("precipitacion_mm") < 0) | (pl.col("et0_mm") < 0)
        | (pl.col("temp_max_c") < pl.col("temp_min_c"))
    ).height
    diario = diario.with_columns(
        pl.when(pl.col("precipitacion_mm") >= 0).then(pl.col("precipitacion_mm")).alias("precipitacion_mm"),
        pl.when(pl.col("et0_mm") >= 0).then(pl.col("et0_mm")).alias("et0_mm"),
        pl.when(pl.col("temp_max_c") >= pl.col("temp_min_c")).then(pl.col("temp_max_c")).alias("temp_max_c"),
        pl.when(pl.col("temp_max_c") >= pl.col("temp_min_c")).then(pl.col("temp_min_c")).alias("temp_min_c"),
    )

    # 4) Nulos de precipitación: se descarta el día. La lluvia es la variable
    #    objetivo y no se debe inventar. Los meses que queden incompletos se
    #    excluyen después, en la agregación con DuckDB.
    #    Los nulos de temperatura se dejan: el promedio mensual los ignora.
    nulos_lluvia = diario.filter(pl.col("precipitacion_mm").is_null()).height
    diario = diario.drop_nulls("precipitacion_mm").sort("codigo", "fecha")

    log.info("Limpieza: %d duplicados, %d valores imposibles, %d días sin dato de lluvia descartados",
             duplicados, imposibles, nulos_lluvia)
    log.info("Datos diarios limpios: %s filas, %d ciudades, %s a %s",
             f"{diario.height:,}", diario["codigo"].n_unique(),
             diario["fecha"].min(), diario["fecha"].max())
    return diario


def guardar_parquet(diario: pl.DataFrame) -> Path:
    ARCHIVO_DIARIO.parent.mkdir(parents=True, exist_ok=True)
    diario.write_parquet(ARCHIVO_DIARIO)
    log.info("Guardado %s (%.1f MB)", ARCHIVO_DIARIO.relative_to(RAIZ),
             ARCHIVO_DIARIO.stat().st_size / 1e6)
    return ARCHIVO_DIARIO


# --------------------------------------------------------------------------
# ETAPA 3 · AGREGACIÓN Y VARIABLES DEL MODELO CON DUCKDB
# --------------------------------------------------------------------------
def _leer_sql(nombre: str, ruta_parquet: Path) -> str:
    """Lee un archivo .sql y le indica dónde está el Parquet."""
    sql = (CARPETA_SQL / nombre).read_text(encoding="utf-8")
    return sql.replace("{ruta_parquet}", ruta_parquet.as_posix())


def agregar_por_region(ruta_parquet: Path, ciudades: pl.DataFrame) -> pl.DataFrame:
    """Ejecuta sql/mensual_por_region.sql: una fila por región y mes, con sus variables."""
    with duckdb.connect() as con:
        con.register("ciudades", ciudades.to_arrow())
        mensual = con.sql(_leer_sql("mensual_por_region.sql", ruta_parquet)).pl()

    if mensual.is_empty():
        raise ErrorETL("La agregación mensual quedó vacía: revisar los datos de data/raw.")
    log.info("Dataset mensual por región: %s filas (%d regiones x %d meses)",
             f"{mensual.height:,}", mensual["region"].n_unique(),
             mensual.height // mensual["region"].n_unique())
    return mensual


def consultas_descriptivas(ruta_parquet: Path, ciudades: pl.DataFrame) -> pl.DataFrame:
    """Climatología 1991-2020: lluvia media por región y mes, y su ranking dentro del año."""
    with duckdb.connect() as con:
        con.register("ciudades", ciudades.to_arrow())
        climatologia = con.sql(_leer_sql("consultas_descriptivas.sql", ruta_parquet)).pl()

    CARPETA_REPORTES.mkdir(parents=True, exist_ok=True)
    climatologia.write_csv(CARPETA_REPORTES / "climatologia_region_mes.csv")

    log.info("Climatología 1991-2020 · meses más y menos lluviosos por región:")
    resumen = (climatologia.group_by("region", maintain_order=True)
               .agg(pl.col("mes").filter(pl.col("ranking") <= 3).alias("top"),
                    pl.col("mes").filter(pl.col("ranking") >= 10).alias("bottom"),
                    pl.col("lluvia_media_mm").sum().round(0).alias("anual")))
    for fila in resumen.iter_rows(named=True):
        log.info("  %-22s anual %5.0f mm | más lluviosos: %s | más secos: %s",
                 fila["region"], fila["anual"], _meses(fila["top"]), _meses(fila["bottom"]))
    return climatologia


def _meses(numeros: list[int]) -> str:
    nombres = "Ene Feb Mar Abr May Jun Jul Ago Sep Oct Nov Dic".split()
    return ", ".join(nombres[n - 1] for n in sorted(numeros))


def ejecutar_etl() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Etapas 2 y 3 completas. Devuelve (ciudades, dataset mensual por región)."""
    diario, ciudades = leer_json_crudos()
    ruta = guardar_parquet(limpiar_datos_diarios(diario))
    mensual = agregar_por_region(ruta, ciudades)
    consultas_descriptivas(ruta, ciudades)
    return ciudades, mensual
