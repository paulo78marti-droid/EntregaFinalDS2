"""
Punto de entrada del proyecto: ejecuta cada etapa del pipeline.

Uso:
    python main.py ingesta            # Etapa 1: descarga los datos de la API a data/raw/
    python main.py ingesta --forzar   # vuelve a descargar aunque ya existan
    python main.py etl                # Etapas 2-4: limpieza (Polars), agregación (DuckDB)
                                      #             y guardado en SQLite (SQLAlchemy)
    python main.py modelo             # Etapa 5: entrena y evalúa leyendo de la base
    python main.py todo               # las tres anteriores, en orden
"""
import argparse
import logging
import sys

from src.base_datos import crear_motor, guardar_predicciones, guardar_resultados_etl, leer_dataset_mensual
from src.config import cargar_config, configurar_logs
from src.etl import ErrorETL, ejecutar_etl
from src.ingesta import ErrorIngesta, ejecutar_ingesta
from src.modelo import ejecutar_modelo


def main() -> int:
    parser = argparse.ArgumentParser(description="Pipeline de precipitaciones por región (Open-Meteo)")
    parser.add_argument("etapa", choices=["ingesta", "etl", "modelo", "todo"],
                        help="etapa del pipeline a ejecutar")
    parser.add_argument("--forzar", action="store_true",
                        help="(ingesta) vuelve a descargar los datos aunque ya existan")
    args = parser.parse_args()

    configurar_logs()
    try:
        cfg = cargar_config()
        motor = crear_motor(cfg.database_url)

        if args.etapa in ("ingesta", "todo"):
            ejecutar_ingesta(cfg, forzar=args.forzar)

        if args.etapa in ("etl", "todo"):
            ciudades, mensual = ejecutar_etl()
            guardar_resultados_etl(motor, ciudades, mensual)

        if args.etapa in ("modelo", "todo"):
            datos = leer_dataset_mensual(motor)          # el modelo lee de la base de datos
            predicciones = ejecutar_modelo(datos, cfg)
            guardar_predicciones(motor, predicciones)

    except (ErrorIngesta, ErrorETL, RuntimeError, ValueError) as error:
        logging.error("El proceso se detuvo: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
