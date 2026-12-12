"""
ETAPA 4 · PERSISTENCIA CON SQLALCHEMY 2.0 (SQLite)

Qué hace:
    Guarda el resultado del ETL en una base SQLite (data/clima.db) usando el
    ORM de SQLAlchemy 2.0. El modelo de la etapa 5 lee sus datos desde acá.

Esquema (normalizado: cada dato se guarda una sola vez):

    regiones (id, nombre)
        │ 1
        ├──< N  ciudades (codigo, nombre, region_id, latitud, longitud, elevacion_m)
        │ 1
        ├──< N  dataset_mensual (region_id, anio, mes, precipitacion_mm, variables...)
        │ 1
        └──< N  predicciones (region_id, anio, mes, clase_real, clase_predicha, probabilidades)

Por qué así:
    - La región se guarda una vez en 'regiones' y las otras tablas la referencian
      con una clave foránea (si se renombra una región, se cambia en un solo lugar).
    - Cada tabla tiene una clave única (por ejemplo región + año + mes), y la carga
      hace "upsert": si la fila existe se actualiza, si no se inserta. Correr el
      ETL dos veces no duplica datos.
    - Todo se guarda dentro de UNA transacción: si algo falla a mitad de camino,
      no se guarda nada y la base queda como estaba (atomicidad, ACID).
"""
import logging
from datetime import date
from pathlib import Path

import pandas as pd
import polars as pl
from sqlalchemy import (Date, Float, ForeignKey, Integer, String, UniqueConstraint, create_engine,
                        func, select)
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

log = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


class Region(Base):
    __tablename__ = "regiones"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    nombre: Mapped[str] = mapped_column(String(40), unique=True)


class Ciudad(Base):
    __tablename__ = "ciudades"
    codigo: Mapped[str] = mapped_column(String(3), primary_key=True)
    nombre: Mapped[str] = mapped_column(String(60))
    region_id: Mapped[int] = mapped_column(ForeignKey("regiones.id"))
    latitud: Mapped[float] = mapped_column(Float)
    longitud: Mapped[float] = mapped_column(Float)
    elevacion_m: Mapped[float | None] = mapped_column(Float)


class DatoMensual(Base):
    __tablename__ = "dataset_mensual"
    __table_args__ = (UniqueConstraint("region_id", "anio", "mes", name="uq_region_anio_mes"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    region_id: Mapped[int] = mapped_column(ForeignKey("regiones.id"))
    anio: Mapped[int] = mapped_column(Integer)
    mes: Mapped[int] = mapped_column(Integer)
    fecha_mes: Mapped[date] = mapped_column(Date)
    precipitacion_mm: Mapped[float] = mapped_column(Float)
    lluvia_mes_anterior: Mapped[float] = mapped_column(Float)
    lluvia_prom_3_meses: Mapped[float] = mapped_column(Float)
    lluvia_mismo_mes_anio_anterior: Mapped[float] = mapped_column(Float)
    temp_media_mes_anterior: Mapped[float | None] = mapped_column(Float)
    mes_sin: Mapped[float] = mapped_column(Float)
    mes_cos: Mapped[float] = mapped_column(Float)
    ciudades_promediadas: Mapped[int] = mapped_column(Integer)


class Prediccion(Base):
    """Predicciones del modelo (etapa 5) para el período de test."""
    __tablename__ = "predicciones"
    __table_args__ = (UniqueConstraint("region_id", "anio", "mes", name="uq_pred_region_anio_mes"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    region_id: Mapped[int] = mapped_column(ForeignKey("regiones.id"))
    anio: Mapped[int] = mapped_column(Integer)
    mes: Mapped[int] = mapped_column(Integer)
    clase_real: Mapped[str] = mapped_column(String(5))
    clase_predicha: Mapped[str] = mapped_column(String(5))
    prob_baja: Mapped[float] = mapped_column(Float)
    prob_media: Mapped[float] = mapped_column(Float)
    prob_alta: Mapped[float] = mapped_column(Float)


def crear_motor(database_url: str) -> Engine:
    """Crea la conexión y las tablas que falten (no borra las existentes)."""
    motor = create_engine(database_url)
    if motor.url.get_backend_name() == "sqlite" and motor.url.database and motor.url.database != ":memory:":
        Path(motor.url.database).parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(motor)
    return motor


def _upsert(sesion: Session, tabla, filas: list[dict], claves: list[str]) -> None:
    """INSERT ... ON CONFLICT DO UPDATE: inserta filas nuevas y actualiza las existentes."""
    if not filas:
        return
    sentencia = insert(tabla).values(filas)
    columnas_a_actualizar = {c.name: sentencia.excluded[c.name]
                             for c in tabla.__table__.columns
                             if c.name not in claves and not c.primary_key}
    if columnas_a_actualizar:
        sentencia = sentencia.on_conflict_do_update(index_elements=claves, set_=columnas_a_actualizar)
    else:  # la tabla solo tiene la clave (ej. regiones): si ya existe, no hay nada que actualizar
        sentencia = sentencia.on_conflict_do_nothing(index_elements=claves)
    sesion.execute(sentencia)


def guardar_resultados_etl(motor: Engine, ciudades: pl.DataFrame, mensual: pl.DataFrame) -> None:
    """Guarda regiones, ciudades y el dataset mensual en una sola transacción."""
    try:
        with Session(motor) as sesion, sesion.begin():   # begin(): commit al final, rollback si falla
            # 1) Regiones
            _upsert(sesion, Region, [{"nombre": r} for r in ciudades["region"].unique().sort()],
                    claves=["nombre"])
            id_region = dict(sesion.execute(select(Region.nombre, Region.id)).all())

            # 2) Ciudades
            filas_ciudades = [
                {"codigo": c["codigo"], "nombre": c["ciudad"], "region_id": id_region[c["region"]],
                 "latitud": c["latitud"], "longitud": c["longitud"], "elevacion_m": c["elevacion_m"]}
                for c in ciudades.iter_rows(named=True)
            ]
            _upsert(sesion, Ciudad, filas_ciudades, claves=["codigo"])

            # 3) Dataset mensual (se reemplaza el nombre de la región por su id)
            filas_mensuales = (mensual
                               .with_columns(pl.col("region").replace_strict(id_region).alias("region_id"))
                               .drop("region")
                               .to_dicts())
            for inicio in range(0, len(filas_mensuales), 500):   # de a 500 filas por sentencia
                _upsert(sesion, DatoMensual, filas_mensuales[inicio:inicio + 500],
                        claves=["region_id", "anio", "mes"])
    except SQLAlchemyError as error:
        raise RuntimeError(f"No se pudo guardar en la base de datos (no se guardó nada): {error}") from error

    with Session(motor) as sesion:
        cantidades = {t.__tablename__: sesion.scalar(select(func.count()).select_from(t))
                      for t in (Region, Ciudad, DatoMensual)}
    log.info("Base de datos actualizada: %s", ", ".join(f"{k}={v}" for k, v in cantidades.items()))


def leer_dataset_mensual(motor: Engine) -> pd.DataFrame:
    """Lee el dataset para el modelo (etapa 5), con el nombre de la región."""
    consulta = (select(Region.nombre.label("region"), DatoMensual)
                .join(Region, Region.id == DatoMensual.region_id)
                .order_by(Region.nombre, DatoMensual.anio, DatoMensual.mes))
    with motor.connect() as conexion:
        datos = pd.read_sql(consulta, conexion)
    return datos.drop(columns=["id", "region_id"])


def guardar_predicciones(motor: Engine, predicciones: pd.DataFrame) -> None:
    """Guarda las predicciones del modelo (upsert, en una transacción)."""
    try:
        with Session(motor) as sesion, sesion.begin():
            id_region = dict(sesion.execute(select(Region.nombre, Region.id)).all())
            filas = (predicciones.assign(region_id=predicciones["region"].map(id_region))
                     .drop(columns="region").to_dict(orient="records"))
            filas = [{k: (v.item() if hasattr(v, "item") else v) for k, v in f.items()} for f in filas]
            _upsert(sesion, Prediccion, filas, claves=["region_id", "anio", "mes"])
    except SQLAlchemyError as error:
        raise RuntimeError(f"No se pudieron guardar las predicciones: {error}") from error
    log.info("Predicciones guardadas en la tabla 'predicciones': %d filas", len(predicciones))
