"""
Configuración del proyecto.

Lee los parámetros del archivo .env (con python-dotenv) y arma todas las
rutas a partir de la carpeta del proyecto. Así el código no tiene rutas
absolutas ni credenciales escritas, y funciona igual en cualquier computadora.
"""
import json
import logging
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

# Carpeta raíz del proyecto (la que contiene main.py)
RAIZ = Path(__file__).resolve().parent.parent
CARPETA_RAW = RAIZ / "data" / "raw"
CARPETA_REPORTES = RAIZ / "reports"
ARCHIVO_CIUDADES = RAIZ / "config" / "ciudades.json"

# Variables diarias que pedimos a la API (nombres oficiales de Open-Meteo)
VARIABLES_DIARIAS = [
    "precipitation_sum",           # lluvia + nieve del día, en mm
    "temperature_2m_max",          # temperatura máxima, en °C
    "temperature_2m_min",          # temperatura mínima, en °C
    "et0_fao_evapotranspiration",  # agua que "pierde" el suelo, en mm
]


@dataclass(frozen=True)
class Config:
    url_api: str
    api_key: str | None
    fecha_inicio: date
    fecha_fin: date
    zona_horaria: str
    timeout: int
    max_reintentos: int
    pausa_entre_pedidos: float
    database_url: str
    anio_inicio_test: int
    random_state: int


def cargar_config() -> Config:
    """Lee el .env y devuelve la configuración ya validada."""
    load_dotenv(RAIZ / ".env")

    cfg = Config(
        url_api=os.getenv("OPEN_METEO_URL", "https://archive-api.open-meteo.com/v1/archive"),
        api_key=os.getenv("OPEN_METEO_API_KEY") or None,
        fecha_inicio=date.fromisoformat(os.getenv("FECHA_INICIO", "1991-01-01")),
        fecha_fin=date.fromisoformat(os.getenv("FECHA_FIN", "2025-12-31")),
        zona_horaria=os.getenv("ZONA_HORARIA", "America/Argentina/Buenos_Aires"),
        timeout=int(os.getenv("TIMEOUT_SEGUNDOS", "60")),
        max_reintentos=int(os.getenv("MAX_REINTENTOS", "4")),
        pausa_entre_pedidos=float(os.getenv("PAUSA_ENTRE_PEDIDOS", "1")),
        database_url=_ruta_sqlite(os.getenv("DATABASE_URL", "sqlite:///data/clima.db")),
        anio_inicio_test=int(os.getenv("ANIO_INICIO_TEST", "2019")),
        random_state=int(os.getenv("RANDOM_STATE", "42")),
    )

    if cfg.fecha_inicio >= cfg.fecha_fin:
        raise ValueError("En el .env, FECHA_INICIO debe ser anterior a FECHA_FIN.")
    return cfg


def _ruta_sqlite(url: str) -> str:
    """Convierte 'sqlite:///data/clima.db' (relativa) en una ruta dentro del proyecto."""
    prefijo = "sqlite:///"
    if url.startswith(prefijo) and not Path(url[len(prefijo):]).is_absolute():
        return prefijo + (RAIZ / url[len(prefijo):]).as_posix()
    return url


def cargar_ciudades() -> list[dict]:
    """Lee la lista de ciudades (con su región y coordenadas) de config/ciudades.json."""
    with open(ARCHIVO_CIUDADES, encoding="utf-8") as archivo:
        return json.load(archivo)


def configurar_logs() -> None:
    """Muestra los mensajes en consola y los guarda en logs/pipeline.log."""
    carpeta_logs = RAIZ / "logs"
    carpeta_logs.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(carpeta_logs / "pipeline.log", encoding="utf-8")],
    )
