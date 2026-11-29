# Clasificación exploratoria de patrones climáticos con ERA5-Land (K-means)

Agrupa los píxeles de Sudamérica según indicadores climáticos derivados de
ERA5-Land mensual (temperatura, precipitación y humedad del suelo).

> **Advertencia.** Con un solo año (p. ej. 2010) los grupos son **estadísticos y
> exploratorios**. No son una clasificación climatológica (Köppen, etc.). 2010 fue
> además un año atípico (El Niño fuerte → La Niña fuerte). Para clima, usar una
> climatología de 10–30 años.

## Instalación

```bash
pip install -r requirements.txt
# opcional: mapas con costas/fronteras y máscara real de Chile
pip install cartopy geopandas
```

## Uso

```bash
python clima_clusters.py datos/era5land_2010.nc --k 5 --salida resultados_clima
```

Opciones útiles:

| Opción | Para qué |
|---|---|
| `--k 6` | K final. Elegirlo mirando `barrido_k.png`, no por costumbre |
| `--tp-modo diario\|mensual\|auto` | Interpretación de `tp` (ver abajo) |
| `--umbral-corr 0.9` | Umbral de redundancia entre variables |
| `--excluir humedad_suelo_capa1` | Prueba de sensibilidad quitando variables |
| `--peso-temp 1.5` | Sensibilidad: más peso a la temperatura (no es una corrección) |
| `--incluir-altitud` | Agrega altitud (variable `z`); el relieve entra por construcción |
| `--limites-chile chile.geojson` | Máscara real de Chile (si no, ventana rectangular aproximada) |

## Metodología y justificación

| Paso | Decisión | Justificación |
|---|---|---|
| Lectura | `xarray` | Aplica `scale_factor`, `add_offset` y `_FillValue`; `h5py` no |
| Precipitación | `tp-modo auto` | En el NetCDF mensual del CDS `tp` suele ser promedio **diario**; en GEE es suma mensual. Confundirlos da errores de ~30× |
| Indicadores | 7 candidatos por píxel | Resumen anual de 12 meses; se descartan píxeles con meses faltantes |
| Redundancia | Filtro automático por \|r\| | K-means usa distancia euclidiana: variables casi idénticas (`swvl1`/`swvl2`) cuentan doble |
| Escalado | `StandardScaler` | Sin él domina la variable de mayor escala (error del script GEE original) |
| Ponderación | Área real de la celda | Una celda de 0.1° es más chica a 55°S que a 5°N |
| PCA | Solo diagnóstico | Muestra qué ejes dominan; no se clusteriza sobre PCs para conservar interpretabilidad |
| Elección de K | Inercia, silueta, DB, CH y estabilidad (ARI) | Ninguna métrica decide sola; sumar interpretabilidad geográfica |
| Etiquetas | Ordenadas de más frío a más cálido | Las etiquetas de K-means son arbitrarias y cambian con la semilla |
| Nombres | Umbrales absolutos sobre medianas (°C y mm) | Con z-scores el desierto salía "frío-seco" por ser más fresco que el promedio continental. Los umbrales (`UMBRALES_PRECIP_MM`, `UMBRALES_TEMP_C`) son convenciones editables; sin evapotranspiración no miden aridez real |

## Salidas (`resultados_clima/`)

`mapa_clusters.png`, `barrido_k.png/csv`, `correlacion_candidatas.png/csv`,
`pca_cargas.csv`, `perfil_clusters.csv`, `perfil_estandarizado.csv`,
`perfil_chile.csv`, `pixeles_clasificados.csv`, `metadatos.json`.

## Limitaciones

- Un solo año; sin validación contra una clasificación externa.
- Amplitud térmica **estacional** (de medias mensuales), no diaria.
- Las etiquetas usan la mediana del grupo; grupos heterogéneos (p. ej. Atacama + Altiplano) quedan en una sola etiqueta. Ver `temp_c_p10/p90` en `perfil_clusters.csv`.
- Silueta, DB y CH se calculan sin pesos y en una muestra de 10 000 píxeles.
