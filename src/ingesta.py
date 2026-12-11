"""
ETAPA 1 · INGESTA DE DATOS DESDE LA API DE OPEN-METEO

Qué hace:
    Para cada ciudad de config/ciudades.json pide a la Historical Weather API
    de Open-Meteo los datos diarios del período configurado en el .env, y
    guarda la respuesta tal cual llega (JSON crudo) en data/raw/<CODIGO>.json.

Por qué así:
    - Un pedido por ciudad: si una falla, se reintenta solo esa.
    - Se guarda el JSON crudo: si algo sale mal más adelante en el ETL, no hace
      falta volver a llamar a la API (cuidamos el límite gratuito de llamadas).
    - Si el archivo de una ciudad ya existe, no se vuelve a descargar
      (salvo con la opción --forzar). Correr la ingesta dos veces no duplica nada.

Errores contemplados:
    - HTTP 400: la API explica el problema en {"error": true, "reason": "..."};
      no se reintenta porque el pedido está mal armado.
    - HTTP 429 (límite de uso): la API gratuita permite 600 llamadas por minuto,
      5.000 por hora y 10.000 por día. Si se superó el límite por minuto, se
      espera un minuto y se reintenta; si se superó el horario o el diario, se
      corta con un mensaje claro (reintentar no sirve).
    - HTTP 5xx (falla del servidor), sin conexión o timeout: se reintenta
      esperando cada vez más (2, 4, 8... segundos).

Peso de cada pedido:
    Open-Meteo no cuenta un pedido como 1 llamada si trae muchos días o variables:
        peso = (días / 14) x (variables / 10)
    35 años x 4 variables pesan unas 365 llamadas. Por eso, entre ciudad y
    ciudad se espera lo necesario para no pasar de 600 llamadas por minuto.
"""
import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path

import requests

from src.config import CARPETA_RAW, VARIABLES_DIARIAS, Config, cargar_ciudades

log = logging.getLogger(__name__)

CODIGOS_REINTENTABLES = {429, 500, 502, 503, 504}

# Límites del plan gratuito de Open-Meteo (llamadas ponderadas)
LIMITE_POR_MINUTO = 600
LIMITE_POR_HORA = 5000
ESPERA_LIMITE_MINUTO = 65  # segundos a esperar si la API responde 429 por el límite por minuto


class ErrorIngesta(Exception):
    """Error de la ingesta con un mensaje claro para el usuario."""


def armar_parametros(ciudad: dict, cfg: Config) -> dict:
    """Arma los parámetros del pedido GET para una ciudad."""
    parametros = {
        "latitude": ciudad["latitud"],
        "longitude": ciudad["longitud"],
        "start_date": cfg.fecha_inicio.isoformat(),
        "end_date": cfg.fecha_fin.isoformat(),
        "daily": ",".join(VARIABLES_DIARIAS),
        "timezone": cfg.zona_horaria,  # obligatorio cuando se piden datos diarios
    }
    if cfg.api_key:  # solo para planes comerciales; se lee del .env, nunca del código
        parametros["apikey"] = cfg.api_key
    return parametros


def pedir_a_la_api(parametros: dict, cfg: Config) -> dict:
    """Hace el GET con reintentos y devuelve el JSON de respuesta."""
    for intento in range(1, cfg.max_reintentos + 1):
        try:
            respuesta = requests.get(cfg.url_api, params=parametros, timeout=cfg.timeout)
        except (requests.ConnectionError, requests.Timeout) as error:
            motivo = f"sin conexión o sin respuesta ({type(error).__name__})"
        else:
            if respuesta.status_code == 200:
                return respuesta.json()
            if respuesta.status_code == 400:
                raise ErrorIngesta(f"La API rechazó el pedido: {_motivo_api(respuesta)}")
            if respuesta.status_code == 429:
                motivo_api = _motivo_api(respuesta)
                if "hour" in motivo_api.lower() or "daily" in motivo_api.lower():
                    raise ErrorIngesta(f"Se alcanzó el límite de uso de la API ({motivo_api}). "
                                       "Esperá una hora (o hasta mañana si es el diario) "
                                       "y volvé a correr: lo ya descargado no se repite.")
            if respuesta.status_code not in CODIGOS_REINTENTABLES:
                raise ErrorIngesta(f"Respuesta inesperada HTTP {respuesta.status_code}: "
                                   f"{_motivo_api(respuesta)}")
            motivo = f"HTTP {respuesta.status_code}"

        if intento == cfg.max_reintentos:
            break
        espera = ESPERA_LIMITE_MINUTO if motivo == "HTTP 429" else 2 ** intento
        log.warning("  Intento %d/%d falló (%s). Reintento en %d s...",
                    intento, cfg.max_reintentos, motivo, espera)
        time.sleep(espera)

    raise ErrorIngesta(f"La API no respondió después de {cfg.max_reintentos} intentos ({motivo}).")


def _motivo_api(respuesta: requests.Response) -> str:
    """Extrae el campo 'reason' que Open-Meteo devuelve cuando hay un error."""
    try:
        return respuesta.json().get("reason", respuesta.text[:200])
    except ValueError:
        return respuesta.text[:200]


def peso_del_pedido(cfg: Config) -> float:
    """Cuántas llamadas 'cuenta' Open-Meteo para un pedido de una ciudad."""
    dias = (cfg.fecha_fin - cfg.fecha_inicio).days + 1
    return max(1.0, (dias / 14) * (len(VARIABLES_DIARIAS) / 10))


def pausa_necesaria(cfg: Config) -> float:
    """Segundos a esperar entre ciudades para no superar el límite por minuto."""
    segundos = math.ceil(peso_del_pedido(cfg) / LIMITE_POR_MINUTO * 60) + 5
    return max(cfg.pausa_entre_pedidos, segundos)


def validar_respuesta(datos: dict) -> int:
    """Controla que la respuesta tenga el bloque 'daily' completo. Devuelve la cantidad de días."""
    diario = datos.get("daily")
    if not diario or "time" not in diario:
        raise ErrorIngesta("La respuesta no trae el bloque 'daily' con fechas.")
    faltantes = [v for v in VARIABLES_DIARIAS if v not in diario]
    if faltantes:
        raise ErrorIngesta(f"Faltan variables en la respuesta: {faltantes}")
    cantidad_dias = len(diario["time"])
    if any(len(diario[v]) != cantidad_dias for v in VARIABLES_DIARIAS):
        raise ErrorIngesta("Las listas de valores no tienen el mismo largo que las fechas.")
    return cantidad_dias


def guardar_json_crudo(ciudad: dict, datos: dict, ruta: Path) -> None:
    """Guarda la respuesta junto con los datos de la ciudad (región incluida)."""
    contenido = {
        "ciudad": ciudad,
        "descargado_el": datetime.now().isoformat(timespec="seconds"),
        "respuesta_api": datos,
    }
    ruta.write_text(json.dumps(contenido, ensure_ascii=False), encoding="utf-8")


def ejecutar_ingesta(cfg: Config, forzar: bool = False) -> list[Path]:
    """Descarga los datos de todas las ciudades. Devuelve la lista de archivos disponibles."""
    CARPETA_RAW.mkdir(parents=True, exist_ok=True)
    ciudades = cargar_ciudades()
    archivos, con_error = [], []

    peso = peso_del_pedido(cfg)
    pausa = pausa_necesaria(cfg)
    log.info("Ingesta: %d ciudades, del %s al %s", len(ciudades), cfg.fecha_inicio, cfg.fecha_fin)
    log.info("Cada pedido pesa ~%.0f llamadas de la API; pausa entre ciudades: %d s",
             peso, pausa)
    if peso * len(ciudades) > LIMITE_POR_HORA:
        log.warning("El total (~%.0f llamadas) supera el límite por hora (%d): "
                    "puede que haya que correr la ingesta en dos tandas.",
                    peso * len(ciudades), LIMITE_POR_HORA)
    for ciudad in ciudades:
        ruta = CARPETA_RAW / f"{ciudad['codigo']}.json"
        if ruta.exists() and not forzar:
            log.info("- %s (%s): ya descargada, se omite", ciudad["ciudad"], ciudad["region"])
            archivos.append(ruta)
            continue

        log.info("- %s (%s): descargando...", ciudad["ciudad"], ciudad["region"])
        try:
            datos = pedir_a_la_api(armar_parametros(ciudad, cfg), cfg)
            dias = validar_respuesta(datos)
        except ErrorIngesta as error:
            log.error("  %s: %s", ciudad["ciudad"], error)
            con_error.append(ciudad["ciudad"])
            continue

        guardar_json_crudo(ciudad, datos, ruta)
        archivos.append(ruta)
        log.info("  OK: %d días guardados en %s", dias, ruta.relative_to(CARPETA_RAW.parent.parent))
        time.sleep(pausa)  # respeta el límite de 600 llamadas por minuto

    log.info("Ingesta terminada: %d ciudades OK, %d con error.", len(archivos), len(con_error))
    if con_error:
        raise ErrorIngesta("No se pudieron descargar: " + ", ".join(con_error) +
                           ". Volvé a correr la ingesta: las ciudades ya descargadas se omiten.")
    return archivos
