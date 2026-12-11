# Estacionalidad de las precipitaciones por región de Argentina

Entrega final · Data Science II · Coderhouse

Pipeline completo de ciencia de datos: **API → ETL → base de datos → modelo**.
Descarga 35 años de clima diario de la API de [Open-Meteo](https://open-meteo.com),
lo procesa con Polars y DuckDB, lo guarda en SQLite con SQLAlchemy y entrena un
clasificador de scikit-learn que lee directamente de la base.

## El problema

**¿En qué época del año se puede esperar más lluvia en cada región de Argentina?**

Para pasar de una pregunta descriptiva a una predictiva, el modelo responde:
*con lo que se sabe hasta el mes anterior, ¿el próximo mes será de lluvia **baja,
media o alta** para su región?*

Cada región se compara con su propia historia (terciles de lluvia mensual), porque
50 mm en un mes es mucho en Cuyo y poco en el NEA. Saber de antemano si viene una
temporada lluviosa sirve para planificar obras al aire libre, cosechas o mantenimiento.

## Resultado principal

![Probabilidad de mes lluvioso por región y mes](reports/3_probabilidad_mes_lluvioso.png)

Probabilidad media que el modelo asignó a que cada mes fuera de lluvia **alta** (2019-2025):

- **NOA:** temporada de lluvias de diciembre a marzo (50 a 66 %); de junio a
  septiembre es casi nula (2 a 6 %).
- **Pampeana:** de noviembre a marzo (47 a 57 %).
- **NEA:** dos temporadas, octubre-diciembre (48 a 52 %) y enero-abril (41 a 48 %).
- **Cuyo:** de octubre a abril, con máximo en marzo (46 %).
- **Patagonia andina:** al revés que el resto del país, de mayo a agosto, con máximo
  en junio (72 %): los frentes del Pacífico descargan en invierno sobre la cordillera.
- **Patagonia extraandina:** lluvias escasas y repartidas en el año, algo mayores en verano.

| Test 2019-2025 | Accuracy | F1 macro |
|---|---|---|
| Azar (3 clases) | 0,33 | 0,33 |
| Línea de base climatológica | 0,50 | 0,48 |
| **Random Forest + GridSearchCV** | **0,54** | **0,51** |

La época del año explica la mayor parte de lo que se puede anticipar; la lluvia y la
temperatura de los meses previos agregan una mejora modesta pero consistente.
El detalle está en [Resultados del modelo](#resultados-del-modelo).

## Regiones y ciudades

| Región | Ciudades |
|---|---|
| NOA | Salta, San Miguel de Tucumán |
| NEA | Posadas, Resistencia |
| Cuyo | Mendoza, San Juan |
| Pampeana | Ensenada, Córdoba |
| Patagonia andina | San Carlos de Bariloche, Esquel |
| Patagonia extraandina | Trelew, Río Gallegos |

Patagonia se divide en dos porque la cordillera y la meseta tienen regímenes de lluvia
opuestos: promediarlas escondería el patrón estacional. La lista se puede cambiar en
`config/ciudades.json` sin tocar el código.

## Arquitectura del pipeline

```
API Open-Meteo ─► data/raw/*.json ─► data/clima_diario.parquet ─► data/clima.db ─► reports/
                    JSON crudo         limpio, 1 fila/ciudad/día     SQLite           métricas,
                                                                                      gráficos
   Etapa 1          Etapa 2 (Polars)   Etapa 3 (DuckDB)   Etapa 4 (SQLAlchemy)  Etapa 5 (scikit-learn)
```

| Etapa | Qué hace | Herramienta | Código |
|---|---|---|---|
| 1 · Ingesta | Descarga los datos diarios de cada ciudad | `requests`, `.env` | `src/ingesta.py` |
| 2 · Limpieza | JSON a tabla, tipos, duplicados, nulos, valores imposibles | Polars | `src/etl.py` |
| 3 · Agregación | Diario a mensual por región y variables del modelo | DuckDB (SQL) | `src/etl.py`, `sql/` |
| 4 · Persistencia | Guarda el dataset en una base normalizada | SQLAlchemy 2.0 + SQLite | `src/base_datos.py` |
| 5 · Modelo | Entrena leyendo de la base, evalúa y guarda predicciones | scikit-learn | `src/modelo.py` |

Cada etapa usa la salida de la anterior, y `main.py` las ejecuta en orden.

## Estructura del repositorio

```
├── main.py                  # punto de entrada: python main.py [ingesta|etl|modelo|todo]
├── requirements.txt         # dependencias
├── .env.example             # plantilla de configuración (copiar como .env)
├── config/
│   └── ciudades.json        # ciudades, regiones y coordenadas
├── src/
│   ├── config.py            # lee el .env y define rutas relativas al proyecto
│   ├── ingesta.py           # Etapa 1
│   ├── etl.py               # Etapas 2 y 3
│   ├── base_datos.py        # Etapa 4 (modelos ORM y carga)
│   └── modelo.py            # Etapa 5
├── sql/
│   ├── mensual_por_region.sql     # dataset del modelo (funciones de ventana)
│   └── consultas_descriptivas.sql # climatología 1991-2020 con RANK()
├── reports/                 # métricas, gráficos y climatología (generados)
├── data/                    # JSON crudos, Parquet y base SQLite (generados, no se suben)
└── logs/                    # registro de cada ejecución (generado, no se sube)
```

## Instalación y ejecución

Requiere **Python 3.10 o superior** (el curso usa 3.12). La API de Open-Meteo no pide
API key para uso no comercial, así que el `.env` funciona tal como viene.

```bash
# 1. Entorno virtual
python -m venv .venv
.venv\Scripts\activate            # Windows (en PowerShell: .venv\Scripts\Activate.ps1)
# source .venv/bin/activate       # Linux / macOS

# 2. Dependencias y configuración
pip install -r requirements.txt
copy .env.example .env            # Windows
# cp .env.example .env            # Linux / macOS

# 3. Ejecutar
python main.py todo               # todo el pipeline, en orden
```

La primera ejecución tarda unos 10 minutos: instalar las librerías y descargar las 12
ciudades (con una pausa de ~42 s entre cada una para respetar el límite de la API).
Después, el pipeline completo tarda alrededor de 1 minuto, porque la ingesta no vuelve
a descargar lo que ya está en `data/raw/`. El detalle de cada ejecución queda en
`logs/pipeline.log`.

> Si al importar una librería aparece un error del tipo `No module named 'sklearn.utils'`,
> la instalación se cortó a mitad de camino. Se repara reinstalando:
> `pip install --ignore-installed --no-cache-dir -r requirements.txt`.

También se puede correr cada etapa por separado:

```bash
python main.py ingesta            # Etapa 1: descarga a data/raw/ (omite lo ya descargado)
python main.py ingesta --forzar   #          vuelve a descargar todo
python main.py etl                # Etapas 2-4: limpieza, agregación y guardado en data/clima.db
python main.py modelo             # Etapa 5: entrena y evalúa leyendo de data/clima.db
```

### Configuración (`.env`)

| Variable | Valor por defecto | Uso |
|---|---|---|
| `OPEN_METEO_URL` | `https://archive-api.open-meteo.com/v1/archive` | Endpoint de la API |
| `OPEN_METEO_API_KEY` | vacío | Solo para planes comerciales; nunca se escribe en el código |
| `FECHA_INICIO`, `FECHA_FIN` | `1991-01-01`, `2025-12-31` | Período a descargar |
| `ZONA_HORARIA` | `America/Argentina/Buenos_Aires` | Obligatoria para datos diarios |
| `TIMEOUT_SEGUNDOS`, `MAX_REINTENTOS`, `PAUSA_ENTRE_PEDIDOS` | `60`, `4`, `1` | Robustez de la descarga |
| `DATABASE_URL` | `sqlite:///data/clima.db` | Base de datos (ruta relativa al proyecto) |
| `ANIO_INICIO_TEST` | `2019` | Desde este año, los datos se usan solo para evaluar |
| `RANDOM_STATE` | `42` | Semilla para resultados reproducibles |

## Detalle de cada etapa

### Etapa 1 · Ingesta (`src/ingesta.py`)

- **Endpoint:** Historical Weather API (reanálisis ERA5), un pedido GET por ciudad con
  `latitude`, `longitude`, `start_date`, `end_date`, `daily` y `timezone`.
- **Variables diarias:** `precipitation_sum` (mm), `temperature_2m_max` y
  `temperature_2m_min` (°C), `et0_fao_evapotranspiration` (mm).
- **Salida:** la respuesta se guarda sin modificar en `data/raw/<CODIGO>.json`, junto con
  la ciudad y su región. Si algo falla más adelante, no hace falta volver a llamar a la API.
- **Límite de uso:** Open-Meteo pondera cada pedido según su tamaño:
  `peso = (días / 14) × (variables / 10)`. Un pedido de 35 años y 4 variables pesa
  ~365 llamadas, y el plan gratuito permite 600 por minuto, 5.000 por hora y 10.000 por
  día. Por eso el script calcula ese peso y espera ~42 s entre ciudades.
- **Manejo de errores:**

  | Situación | Qué hace |
  |---|---|
  | HTTP 400 | Muestra el motivo que devuelve la API (`reason`) y no reintenta |
  | HTTP 429, límite por minuto | Espera 65 s y reintenta |
  | HTTP 429, límite por hora o por día | Se detiene con un mensaje que dice cuánto esperar |
  | HTTP 5xx, sin conexión o timeout | Reintenta con espera creciente (2, 4, 8 s) |
  | Respuesta incompleta | Valida que estén todas las variables y que las listas tengan el mismo largo |

- **Idempotencia:** las ciudades ya descargadas se omiten. Si alguna falla, alcanza con
  volver a correr: solo se descargan las que faltan.

### Etapa 2 · Limpieza con Polars (`src/etl.py`)

Los 12 JSON se convierten en una tabla de **153.408 filas** (una por ciudad y día) y se
guardan en `data/clima_diario.parquet`. Parquet es columnar y comprimido: ocupa menos de
1 MB y se lee mucho más rápido que un CSV.

| Control | Qué se hace | Resultado |
|---|---|---|
| Nombres y tipos | Columnas en español con unidad (`precipitacion_mm`, `temp_max_c`...); fecha como `Date`, medidas como `Float32` (la mitad de memoria que `Float64`) | — |
| Duplicados | Un solo registro por ciudad y fecha | 0 |
| Valores imposibles | Lluvia o evapotranspiración negativas, o máxima menor que mínima: pasan a nulo | 0 |
| Nulos de lluvia | Se descarta el día: la lluvia es lo que se quiere predecir y no se inventa. Los meses incompletos se excluyen en la etapa 3 | 0 |
| Nulos de temperatura | Se dejan: el promedio mensual los ignora | 0 |

### Etapa 3 · Agregación con DuckDB (`sql/`)

DuckDB consulta el Parquet directamente con SQL, sin cargarlo antes en una base.

**`sql/mensual_por_region.sql`** arma el dataset del modelo en tres pasos:

1. Suma la lluvia de cada mes por ciudad (solo meses completos).
2. Promedia las dos ciudades de cada región.
3. Calcula las variables con funciones de ventana. Todas miran solo meses
   **anteriores**, es decir, lo que se sabe antes de que empiece el mes que se predice:

| Variable | Cálculo SQL | Para qué sirve |
|---|---|---|
| `lluvia_mes_anterior` | `LAG(precipitacion_mm, 1)` | Si viene un período húmedo o seco |
| `lluvia_prom_3_meses` | `AVG(...) OVER (ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING)` | Tendencia de la estación |
| `lluvia_mismo_mes_anio_anterior` | `LAG(precipitacion_mm, 12)` | Memoria estacional |
| `temp_media_mes_anterior` | `LAG(temp_media_c, 1)` | Estado térmico previo |
| `mes_sin`, `mes_cos` | `sin` y `cos` de `2π·mes/12` | El mes como ángulo: diciembre queda al lado de enero |

Resultado: **2.448 filas** (6 regiones × 408 meses, de 1992 a 2025; 1991 se usa solo
como historia para la variable de 12 meses).

**`sql/consultas_descriptivas.sql`** calcula la climatología 1991-2020 (la normal de
30 años): lluvia media de cada mes por región, su porcentaje del total anual y un
`RANK()` dentro de cada región. Se guarda en `reports/climatologia_region_mes.csv`.

| Región | Lluvia anual | Meses más lluviosos | Meses más secos |
|---|---|---|---|
| NOA | ~2.120 mm (ver [Limitaciones](#limitaciones)) | Ene, Feb, Mar | Jun, Jul, Ago |
| NEA | ~1.630 mm | Abr, Oct, Nov | Jun, Jul, Ago |
| Pampeana | ~930 mm | Dic, Ene, Feb | Jun, Jul, Ago |
| Patagonia andina | ~940 mm | Jun, Jul, Ago | Ene, Feb, Mar |
| Cuyo | ~320 mm | Dic, Ene, Mar | Jun, Jul, Ago |
| Patagonia extraandina | ~280 mm | Dic, Ene, Feb | Jul, Ago, Sep |

### Etapa 4 · Persistencia con SQLAlchemy 2.0 (`src/base_datos.py`)

Base SQLite `data/clima.db`, definida con el ORM de SQLAlchemy 2.0
(`DeclarativeBase`, `Mapped`, `mapped_column`):

```
regiones (id, nombre)
   │ 1
   ├──< N  ciudades (codigo, nombre, region_id, latitud, longitud, elevacion_m)
   │ 1
   ├──< N  dataset_mensual (region_id, anio, mes, precipitacion_mm, variables del modelo...)
   │ 1
   └──< N  predicciones (region_id, anio, mes, clase_real, clase_predicha, probabilidades)
```

- **Normalizada:** la región se guarda una sola vez y las otras tablas la referencian
  con una clave foránea.
- **Sin duplicados:** cada tabla tiene una clave única (por ejemplo región + año + mes) y
  la carga hace *upsert* (`INSERT ... ON CONFLICT DO UPDATE`). Correr el pipeline dos
  veces deja las mismas filas.
- **Transacción única:** cada carga se hace dentro de una transacción. Si algo falla, no
  se guarda nada y la base queda como estaba (atomicidad, ACID).

### Etapa 5 · Modelo (`src/modelo.py`)

1. **Datos:** se lee `dataset_mensual` desde `data/clima.db`.
2. **Partición temporal:** entrenamiento 1992-2018 (1.944 filas), test 2019-2025
   (504 filas). Nunca se mezclan años, para que el modelo no "vea el futuro".
3. **Clase objetivo:** terciles de lluvia mensual de cada región, calculados **solo con
   los años de entrenamiento** y aplicados a todo el período. Los cortes en mm quedan en
   `reports/metricas.json`.
4. **Pipeline de scikit-learn:** `ColumnTransformer` (región → `OneHotEncoder`;
   numéricas → `SimpleImputer` + `StandardScaler`) + `RandomForestClassifier` con
   `class_weight="balanced"`. Como todo está dentro del pipeline, el preprocesamiento se
   ajusta solo con datos de entrenamiento: no hay fuga de datos.
5. **GridSearchCV** sobre `n_estimators`, `max_depth` y `min_samples_leaf`, con
   `TimeSeriesSplit` (5 pliegues; cada uno valida con años posteriores a los que entrena)
   y **F1 macro** como métrica, para que las tres clases pesen lo mismo.
6. **Línea de base climatológica:** predecir siempre la clase más frecuente de esa región
   en ese mes. Mide si el modelo aporta algo más que el calendario.
7. **Salidas:** `reports/metricas.json`, tres gráficos, el modelo entrenado
   (`reports/modelo_lluvia.joblib`) y la tabla `predicciones` en la base.

## Resultados del modelo

**Test 2019-2025 (504 meses-región):**

| | Accuracy | F1 macro |
|---|---|---|
| Azar (3 clases) | 0,33 | 0,33 |
| Línea de base climatológica | 0,50 | 0,48 |
| **Random Forest (GridSearchCV)** | **0,54** | **0,51** |
| Random Forest en entrenamiento | 0,65 | 0,64 |
| Validación cruzada (`TimeSeriesSplit`) | — | 0,50 |

| Clase | Precision | Recall | F1 |
|---|---|---|---|
| baja | 0,70 | 0,64 | 0,66 |
| media | 0,42 | 0,27 | 0,33 |
| alta | 0,45 | 0,71 | 0,55 |

Mejores hiperparámetros: `max_depth=8`, `min_samples_leaf=10`, `n_estimators=400`.

![Matriz de confusión](reports/2_matriz_confusion.png)

**Interpretación:**

- El modelo supera al azar por amplio margen y a la línea de base climatológica por
  3 a 4 puntos. La mayor parte de lo que se puede anticipar lo explica la **época del
  año**; los meses previos agregan una mejora modesta.
- Distingue bien los meses **secos** (F1 0,66) y detecta el 71 % de los meses
  **lluviosos**. La clase **media** es la más difícil: está "entre medio" y se confunde
  con las otras dos.
- **Sobreajuste controlado:** la primera grilla permitía árboles sin límite de
  profundidad y daba F1 0,79 en entrenamiento contra 0,49 en test. Se acotó la grilla
  (`max_depth` ≤ 8, `min_samples_leaf` ≥ 10) y la brecha bajó a 0,13, con un resultado
  en test igual o mejor. La validación cruzada (0,50) y el test (0,51) coinciden, señal
  de que la estimación es estable.
- **Variables más importantes:** temperatura media del mes anterior, lluvia del mismo
  mes del año anterior, lluvia del mes anterior y el mes del año (`mes_cos`).

![Climatología región por mes](reports/1_climatologia_region_mes.png)

## Validación desde cero

Siguiendo la consigna, se borraron la base de datos y todos los resultados generados y se
volvió a ejecutar el pipeline completo siguiendo este README:

1. Se borraron `data/clima.db`, `data/clima_diario.parquet` y todo el contenido
   generado de `reports/`.
2. Se ejecutó `python main.py todo`.
3. Además, se probó una copia limpia del repositorio (solo los archivos versionados) en
   un entorno virtual nuevo, instalando únicamente con `pip install -r requirements.txt`.

Ambas ejecuciones terminaron sin errores y reprodujeron exactamente los mismos
resultados: 153.408 filas diarias, 2.448 filas mensuales, 504 predicciones guardadas y
F1 macro de 0,514 en test. Los JSON de `data/raw/` se conservaron para no repetir la
descarga; la ingesta los detecta y los omite (con `--forzar` se vuelven a descargar).

## Limitaciones

- **Resolución de ERA5:** el reanálisis trabaja con una grilla de ~25 km. La celda de
  Salta incluye parte de las sierras, por eso el NOA muestra ~2.100 mm anuales, más que
  lo medido en la ciudad. No afecta al modelo, porque cada región se compara con su
  propia historia.
- **Dos ciudades por región:** alcanza para captar el patrón estacional, pero no la
  variabilidad interna de regiones grandes como la Pampeana o la Patagonia.
- **Período de test más seco que el histórico:** el 44 % de los meses de 2019-2025 cayó
  en la clase "baja" (lo esperable es 33 %), en coincidencia con los años de La Niña
  2020-2023. Esto penaliza un poco las métricas.
- **Variables solo locales:** el modelo no usa índices climáticos globales como El Niño
  (ENSO), que influyen en la lluvia de varias regiones. Sumarlos es la mejora natural
  siguiente.

## Fuente de datos y licencia

Datos meteorológicos: [Open-Meteo.com](https://open-meteo.com), licencia
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reanálisis ERA5 (Copernicus / ECMWF).
