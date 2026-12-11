-- =====================================================================
-- Dataset mensual por región + variables del modelo (DuckDB)
-- Lee directamente el Parquet generado por la limpieza con Polars.
-- La tabla "ciudades" (código -> región) la registra Python antes de ejecutar.
-- =====================================================================

-- 1) De diario a mensual, por ciudad
WITH mensual_ciudad AS (
    SELECT
        d.codigo,
        c.region,
        year(d.fecha)                  AS anio,
        month(d.fecha)                 AS mes,
        SUM(d.precipitacion_mm)        AS precipitacion_mm,   -- lluvia total del mes
        AVG((d.temp_max_c + d.temp_min_c) / 2) AS temp_media_c,
        COUNT(*)                       AS dias_con_dato,
        day(last_day(min(d.fecha)))    AS dias_del_mes
    FROM read_parquet('{ruta_parquet}') AS d
    JOIN ciudades AS c ON c.codigo = d.codigo
    GROUP BY d.codigo, c.region, anio, mes
),

-- 2) De ciudad a región: promedio de las ciudades de cada región.
--    Solo se usan meses completos (si faltan días, la suma subestima la lluvia).
mensual_region AS (
    SELECT
        region,
        anio,
        mes,
        AVG(precipitacion_mm) AS precipitacion_mm,
        AVG(temp_media_c)     AS temp_media_c,
        COUNT(*)              AS ciudades_promediadas
    FROM mensual_ciudad
    WHERE dias_con_dato = dias_del_mes
    GROUP BY region, anio, mes
),

-- 3) Variables del modelo con funciones de ventana.
--    Todas miran solo meses ANTERIORES: lo que se sabe antes de que empiece el mes.
variables AS (
    SELECT
        region,
        anio,
        mes,
        make_date(anio, mes, 1)                          AS fecha_mes,
        ROUND(precipitacion_mm, 2)                       AS precipitacion_mm,      -- lo que se quiere predecir
        ROUND(LAG(precipitacion_mm, 1)  OVER w, 2)       AS lluvia_mes_anterior,
        ROUND(AVG(precipitacion_mm) OVER (
                  PARTITION BY region ORDER BY anio, mes
                  ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING), 2) AS lluvia_prom_3_meses,
        ROUND(LAG(precipitacion_mm, 12) OVER w, 2)       AS lluvia_mismo_mes_anio_anterior,
        ROUND(LAG(temp_media_c, 1)      OVER w, 2)       AS temp_media_mes_anterior,
        -- El mes como ángulo: así diciembre (12) queda "al lado" de enero (1)
        ROUND(sin(2 * pi() * mes / 12), 4)               AS mes_sin,
        ROUND(cos(2 * pi() * mes / 12), 4)               AS mes_cos,
        ciudades_promediadas
    FROM mensual_region
    WINDOW w AS (PARTITION BY region ORDER BY anio, mes)
)

-- El primer año de cada región no tiene "mismo mes del año anterior": se descarta
SELECT *
FROM variables
WHERE lluvia_mismo_mes_anio_anterior IS NOT NULL
ORDER BY region, anio, mes;
