-- =====================================================================
-- Climatología 1991-2020 (normal de 30 años): ¿cuándo llueve más en cada región?
-- Lluvia media de cada mes por región, su peso en el total anual y su ranking.
-- =====================================================================
WITH mensual_ciudad AS (
    SELECT c.region, d.codigo, year(d.fecha) AS anio, month(d.fecha) AS mes,
           SUM(d.precipitacion_mm) AS precipitacion_mm
    FROM read_parquet('{ruta_parquet}') AS d
    JOIN ciudades AS c ON c.codigo = d.codigo
    WHERE year(d.fecha) BETWEEN 1991 AND 2020
    GROUP BY c.region, d.codigo, anio, mes
),
climatologia AS (
    SELECT region, mes,
           AVG(precipitacion_mm) AS lluvia_media_mm,
           MAX(precipitacion_mm) AS lluvia_maxima_mm      -- el mes más lluvioso registrado en alguna ciudad de la región
    FROM mensual_ciudad
    GROUP BY region, mes
)
SELECT
    region,
    mes,
    ROUND(lluvia_media_mm, 1)                                          AS lluvia_media_mm,
    ROUND(lluvia_maxima_mm, 1)                                         AS lluvia_maxima_mm,
    ROUND(100 * lluvia_media_mm / SUM(lluvia_media_mm) OVER (PARTITION BY region), 1)
                                                                       AS pct_del_anio,
    RANK() OVER (PARTITION BY region ORDER BY lluvia_media_mm DESC)    AS ranking
FROM climatologia
ORDER BY region, mes;
