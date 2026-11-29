#!/usr/bin/env python3
"""Agrupa patrones climáticos de ERA5-Land mediante K-means.

Ejemplo:
    python clima_clusters.py ruta/al/archivo.nc --k 5

Los grupos obtenidos con un solo año describen ese periodo y deben
interpretarse como exploratorios. No equivalen a una clasificación
climatológica de largo plazo, como Köppen.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Permite guardar gráficos sin abrir ventanas.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xarray as xr
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

try:  # Cartopy mejora los mapas, pero no es obligatorio.
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    HAY_CARTOPY = True
except ImportError:
    HAY_CARTOPY = False

log = logging.getLogger("clima")

RADIO_TIERRA_KM = 6371.0088
UMBRAL_TP_DIARIO_MM = 200.0  # ver precip_mensual_mm()

# Rangos orientativos para describir los grupos a partir de sus medianas.
# No son umbrales oficiales ni sustituyen una clasificación climática.
# En precipitación se usa el límite superior de cada intervalo (mm/año).
UMBRALES_PRECIP_MM = [(250, "árido"), (500, "semiárido"), (1000, "subhúmedo"),
                      (2000, "húmedo"), (float("inf"), "muy húmedo")]
# Rangos de temperatura media anual (°C).
UMBRALES_TEMP_C = [(8, "frío"), (16, "fresco"), (22, "templado"),
                   (float("inf"), "cálido")]
CV_ESTACIONAL = 0.8  # Valor a partir del cual se describe la lluvia como estacional.

# Orden de evaluación de los indicadores. Si dos aportan información muy
# similar, se conserva el primero y se descarta el siguiente.
CANDIDATAS = [
    "temp_media_c",
    "temp_amplitud_c",
    "temp_min_mes_c",
    "log_precip_anual",
    "precip_cv_mensual",
    "humedad_suelo_capa1",
    "humedad_suelo_capa2",
]



# 1. LECTURA Y VALIDACIÓN DEL NETCDF

def leer_netcdf(ruta: Path) -> xr.Dataset:
    """Abre el NetCDF y prepara sus coordenadas para el análisis.

    xarray interpreta los atributos de escala y los valores ausentes del
    archivo. Así se evita tratar valores de relleno como observaciones reales.
    """
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el archivo: {ruta}")
    ds = xr.open_dataset(ruta)

    # Los nombres de las coordenadas pueden variar según cómo se descargó el archivo.
    renombres = {}
    for candidatos, nuevo in [(("valid_time", "time"), "tiempo"),
                              (("latitude", "lat"), "lat"),
                              (("longitude", "lon"), "lon")]:
        for c in candidatos:
            if c in ds.coords or c in ds.dims:
                if c != nuevo:
                    renombres[c] = nuevo
                break
        else:
            raise KeyError(f"No encuentro la coordenada {candidatos}")
    ds = ds.rename(renombres)

    faltan = [v for v in ("t2m", "tp", "swvl1", "swvl2") if v not in ds]
    if faltan:
        raise KeyError(f"Faltan variables en el NetCDF: {faltan}")

    # Llevar las longitudes al intervalo habitual y ordenar la malla y las fechas.
    ds = ds.assign_coords(lon=((ds["lon"] + 180) % 360) - 180)
    ds = ds.sortby("lon").sortby("tiempo")
    return ds


def validar_periodo(tiempo: pd.DatetimeIndex) -> None:
    """Comprueba que el archivo contenga los doce meses necesarios."""
    if len(tiempo) != 12 or tiempo.month.nunique() != 12:
        raise ValueError(
            f"Se esperaban 12 meses distintos; hay {len(tiempo)} "
            f"({tiempo.min().date()} a {tiempo.max().date()})."
        )
    if tiempo.year.nunique() > 1:
        log.warning("El archivo abarca más de un año; se tratará como un solo ciclo.")



# 2. INDICADORES CLIMÁTICOS
# ---------------------------------------------------------------------
def precip_mensual_mm(tp_m: np.ndarray, tiempo: pd.DatetimeIndex, modo: str) -> np.ndarray:
    """Convierte la precipitación a acumulados mensuales expresados en mm.

    El significado de `tp` depende del producto descargado: puede representar
    un promedio diario o un acumulado mensual. El modo automático usa la
    mediana anual como orientación para decidir cómo interpretar los datos.
    La decisión queda registrada en el log para poder revisarla.
    """
    tp_mm = np.clip(tp_m * 1000.0, 0.0, None)  # Convertir metros a milímetros y evitar valores negativos.
    if modo == "auto":
        mediana = float(np.nanmedian(tp_mm.sum(axis=0)))
        modo = "diario" if mediana < UMBRAL_TP_DIARIO_MM else "mensual"
        log.info("tp-modo=auto -> '%s' (mediana anual sin corregir: %.1f mm)", modo, mediana)
    if modo == "diario":
        dias = tiempo.days_in_month.to_numpy()[:, None, None]
        tp_mm = tp_mm * dias
    return tp_mm


def calcular_indicadores(t2m_k, tp_mm, swvl1, swvl2) -> dict[str, np.ndarray]:
    """Calcula indicadores climáticos para cada píxel a partir de los datos mensuales.

    Si falta algún mes, el indicador queda como NaN. Más adelante se excluyen
    esos píxeles para trabajar con periodos completos y comparables.
    """
    t = t2m_k - 273.15  # Pasar la temperatura de Kelvin a grados Celsius.
    media_p = tp_mm.mean(axis=0)
    return {
        "temp_media_c": t.mean(axis=0),
        # Diferencia entre el mes más cálido y el más frío; no es una amplitud diaria.
        "temp_amplitud_c": t.max(axis=0) - t.min(axis=0),
        # Se conserva como indicador candidato; luego se revisa si aporta
        # información adicional respecto de la temperatura media.
        "temp_min_mes_c": t.min(axis=0),
        # log1p reduce la asimetría de la precipitación y permite manejar ceros.
        "log_precip_anual": np.log1p(tp_mm.sum(axis=0)),
        # El coeficiente de variación resume cuánto cambia la lluvia entre meses.
        # El mínimo del denominador evita divisiones por valores cercanos a cero.
        "precip_cv_mensual": tp_mm.std(axis=0) / np.maximum(media_p, 0.1),
        "humedad_suelo_capa1": swvl1.mean(axis=0),
        "humedad_suelo_capa2": swvl2.mean(axis=0),
    }


def areas_pixel_km2(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Calcula el área aproximada de cada celda de la malla, en km².

    Las celdas de una malla de latitud-longitud no tienen la misma superficie:
    disminuyen hacia los polos. Estos pesos permiten considerar esa diferencia
    tanto al ajustar K-means como al resumir los grupos.
    """
    dlat = np.abs(np.diff(lat).mean())
    dlon = np.abs(np.diff(lon).mean())
    lat_r = np.deg2rad(lat)
    franja = np.sin(lat_r + np.deg2rad(dlat) / 2) - np.sin(lat_r - np.deg2rad(dlat) / 2)
    area_lat = RADIO_TIERRA_KM**2 * np.deg2rad(dlon) * np.abs(franja)
    return np.repeat(area_lat[:, None], len(lon), axis=1)



# 3. SELECCIÓN DE VARIABLES (REDUNDANCIA)
# ---------------------------------------------------------------------
def filtrar_redundantes(df: pd.DataFrame, umbral: float):
    """Descarta indicadores muy correlacionados con alguno ya seleccionado.

    Como K-means se basa en distancias, mantener variables casi duplicadas
    puede dar demasiado peso a un mismo fenómeno. El umbral deja explícito
    el criterio usado para reducir esa redundancia.
    """
    corr = df.corr().abs()
    mantener, descartadas = [], {}
    for col in df.columns:
        choque = [m for m in mantener if corr.loc[col, m] > umbral]
        if choque:
            descartadas[col] = {"redundante_con": choque[0],
                                "r": round(float(corr.loc[col, choque[0]]), 3)}
        else:
            mantener.append(col)
    return mantener, descartadas



# 4. ESTADÍSTICOS PONDERADOS
# ---------------------------------------------------------------------
def media_pond(x, w):
    return np.average(x, weights=w, axis=0)


def sd_pond(x, w):
    m = media_pond(x, w)
    return np.sqrt(np.average((x - m) ** 2, weights=w, axis=0))



# 5. ELECCIÓN DE K
# --------------------------------------------------------------------
def estabilidad_ari(X, w, k, semilla, repeticiones=5):
    """Evalúa si los grupos se mantienen al ajustar K-means con distintas muestras.

    Cada ajuste clasifica el conjunto completo y luego se comparan ambas
    particiones mediante el índice ARI. Valores bajos indican que la solución
    cambia bastante según la muestra utilizada.
    """
    rng = np.random.default_rng(semilla + k)
    aris = []
    for _ in range(repeticiones):
        perm = rng.permutation(len(X))
        a_idx, b_idx = perm[: len(X) // 2], perm[len(X) // 2:]
        ma = KMeans(k, n_init=5, random_state=int(rng.integers(1_000_000))).fit(
            X[a_idx], sample_weight=w[a_idx])
        mb = KMeans(k, n_init=5, random_state=int(rng.integers(1_000_000))).fit(
            X[b_idx], sample_weight=w[b_idx])
        aris.append(adjusted_rand_score(ma.predict(X), mb.predict(X)))
    return float(np.mean(aris)), float(np.std(aris))


def barrido_k(X, w, ks, semilla, n_eval=10_000) -> pd.DataFrame:
    """Calcula métricas de ajuste y estabilidad para distintos valores de K.

    No se fija K de antemano. Se revisan varias métricas porque ninguna
    determina por sí sola cuántos grupos conviene usar. La decisión también
    debe considerar si los perfiles resultan interpretables geográficamente.
    Las métricas de validación se calculan sobre una muestra para reducir
    el costo computacional, especialmente el de la silueta.
    """
    rng = np.random.default_rng(semilla)
    idx = rng.choice(len(X), size=min(n_eval, len(X)), replace=False)
    filas = []
    for k in ks:
        km = KMeans(k, n_init=20, random_state=semilla).fit(X, sample_weight=w)
        lab = km.labels_
        ari_m, ari_s = estabilidad_ari(X, w, k, semilla)
        filas.append({
            "k": k,
            "inercia": km.inertia_,
            "silhouette": silhouette_score(X[idx], lab[idx]),
            "davies_bouldin": davies_bouldin_score(X[idx], lab[idx]),
            "calinski_harabasz": calinski_harabasz_score(X[idx], lab[idx]),
            "estabilidad_ari": ari_m,
            "estabilidad_ari_sd": ari_s,
        })
        log.info("K=%d  silueta=%.3f  ARI=%.3f", k, filas[-1]["silhouette"], ari_m)
    return pd.DataFrame(filas)


def grafico_barrido(df: pd.DataFrame, ruta: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    paneles = [("inercia", "Inercia (codo)"), ("silhouette", "Silueta (↑ mejor)"),
               ("davies_bouldin", "Davies-Bouldin (↓ mejor)"),
               ("estabilidad_ari", "Estabilidad ARI (↑ mejor)")]
    for ax, (col, titulo) in zip(axs.ravel(), paneles):
        ax.plot(df["k"], df[col], marker="o")
        ax.set_title(titulo)
        ax.grid(alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("K")
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)



# 6. PERFILES E INTERPRETACIÓN
# ---------------------------------------------------------------------
def reordenar_por_temperatura(labels, temp, w):
    """Ordena las etiquetas desde el grupo de menor hasta el de mayor temperatura.

    K-means asigna etiquetas sin un orden climático. Ordenarlas por temperatura
    facilita comparar resultados y leer los mapas entre distintas ejecuciones.
    """
    ks = np.unique(labels)
    medias = np.array([media_pond(temp[labels == k], w[labels == k]) for k in ks])
    mapa = np.empty(ks.max() + 1, dtype=int)
    mapa[ks[np.argsort(medias)]] = np.arange(len(ks))
    return mapa[labels]


def perfiles(tabla: pd.DataFrame, columnas: list[str]):
    """Resume cada grupo con estadísticas ponderadas por la superficie de sus píxeles."""
    w = tabla["area_km2"].to_numpy()
    vals = tabla[columnas].to_numpy()
    mu_g, sd_g = media_pond(vals, w), sd_pond(vals, w)
    filas, filas_z = [], []
    for c in sorted(tabla["cluster"].unique()):
        m = (tabla["cluster"] == c).to_numpy()
        mu, sd = media_pond(vals[m], w[m]), sd_pond(vals[m], w[m])
        base = {"cluster": c, "n_pixeles": int(m.sum()),
                "area_km2": float(w[m].sum()),
                "pct_area": 100 * float(w[m].sum() / w.sum())}
        # Se agregan mediana y percentiles para mostrar la variabilidad interna.
        # Esto ayuda a detectar grupos que reúnen zonas climáticas muy distintas.
        extra = {}
        for pref, col in (("temp_c", "temp_media_c"), ("precip_mm", "precip_anual_mm"),
                          ("cv", "precip_cv_mensual")):
            if col in tabla:
                x = tabla.loc[m, col]
                extra[f"{pref}_mediana"] = float(x.median())
                extra[f"{pref}_p10"] = float(x.quantile(0.10))
                extra[f"{pref}_p90"] = float(x.quantile(0.90))
        filas.append({**base, **{f"{n}_media": v for n, v in zip(columnas, mu)},
                      **{f"{n}_sd": v for n, v in zip(columnas, sd)}, **extra})
        filas_z.append({"cluster": c, **dict(zip(columnas, (mu - mu_g) / sd_g))})
    return pd.DataFrame(filas), pd.DataFrame(filas_z).set_index("cluster")


def _clase(valor: float, umbrales) -> str:
    return next(nombre for limite, nombre in umbrales if valor < limite)


def etiqueta_descriptiva(temp_c: float, precip_mm: float, cv: float) -> str:
    """Asigna una descripción sencilla a partir de temperatura y precipitación.

    Los umbrales absolutos permiten describir cada grupo en unidades físicas,
    en lugar de compararlo únicamente con el promedio del continente.

    Esta etiqueta es orientativa: la aridez también depende de la demanda
    evaporativa de la atmósfera, que aquí no se incorpora. Por eso, los rangos
    utilizados son convenciones descriptivas y no una clasificación oficial.
    """
    temp = _clase(temp_c, UMBRALES_TEMP_C)
    humedad = _clase(precip_mm, UMBRALES_PRECIP_MM)
    estacional = " estacional" if (cv > CV_ESTACIONAL and precip_mm >= UMBRALES_PRECIP_MM[0][0]) else ""
    return f"{temp}-{humedad}{estacional}"



# 7. MAPAS Y GRÁFICOS
# -------------------------------------------------- ------------------
def mapa(z, lon, lat, titulo, ruta, cmap="viridis", discreto=None, etiquetas=None):
    kw = {"subplot_kw": {"projection": ccrs.PlateCarree()}} if HAY_CARTOPY else {}
    fig, ax = plt.subplots(figsize=(8, 10), **kw)
    extra = {"transform": ccrs.PlateCarree()} if HAY_CARTOPY else {}
    if discreto:
        cm = ListedColormap(plt.get_cmap("tab10").colors[:discreto])
        im = ax.pcolormesh(lon, lat, z, cmap=cm, vmin=-0.5, vmax=discreto - 0.5,
                           shading="auto", **extra)
        cb = fig.colorbar(im, ax=ax, ticks=range(discreto), shrink=0.6)
        if etiquetas:
            cb.ax.set_yticklabels(etiquetas)
    else:
        im = ax.pcolormesh(lon, lat, z, cmap=cmap, shading="auto", **extra)
        fig.colorbar(im, ax=ax, shrink=0.6)
    if HAY_CARTOPY:
        ax.coastlines(linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.4)
        ax.gridlines(draw_labels=True, alpha=0.3)
    else:
        ax.set_xlabel("Longitud")
        ax.set_ylabel("Latitud")
        ax.grid(alpha=0.2)
    ax.set_title(titulo)
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)


def grafico_correlacion(corr: pd.DataFrame, ruta: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlación entre indicadores candidatos")
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)


def grafico_perfil_z(perfil_z: pd.DataFrame, nombres: dict, ruta: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for c in perfil_z.index:
        ax.plot(perfil_z.columns, perfil_z.loc[c], marker="o", label=nombres[c])
    ax.axhline(0, ls="--", lw=1, color="k")
    ax.set_ylabel("Desviaciones estándar respecto al promedio (z)")
    ax.set_title("Perfil estandarizado de cada grupo (todos los indicadores)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)


# 8. CHILE
# ---------------------------------------------------------------------
def seleccionar_chile(tabla: pd.DataFrame, limites: Path | None) -> pd.DataFrame:
    """Selecciona los píxeles de Chile mediante límites geográficos.

    Si no se entrega un shapefile o GeoJSON, se utiliza un rectángulo
    aproximado que también puede incluir zonas de países vecinos.
    """
    if limites is not None:
        import geopandas as gpd

        poligonos = gpd.read_file(limites).to_crs("EPSG:4326")
        pts = gpd.GeoDataFrame(
            tabla, geometry=gpd.points_from_xy(tabla["lon"], tabla["lat"]), crs="EPSG:4326")
        unido = gpd.sjoin(pts, poligonos[["geometry"]], predicate="within", how="inner")
        return pd.DataFrame(unido[tabla.columns])
    log.warning("Sin --limites-chile: se usa una ventana rectangular APROXIMADA.")
    m = tabla["lat"].between(-56, -17) & tabla["lon"].between(-76, -66)
    return tabla.loc[m].copy()



# 9. PROGRAMA PRINCIPAL
# ---------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("netcdf", type=Path, help="Archivo NetCDF mensual de ERA5-Land")
    p.add_argument("--salida", type=Path, default=Path("resultados_clima"))
    p.add_argument("--k", type=int, default=5,
                   help="K final (punto de partida; justificar con el barrido)")
    p.add_argument("--k-min", type=int, default=2)
    p.add_argument("--k-max", type=int, default=10)
    p.add_argument("--sin-barrido", action="store_true", help="Omite el barrido de K")
    p.add_argument("--semilla", type=int, default=123)
    p.add_argument("--umbral-corr", type=float, default=0.90,
                   help="|r| sobre el cual una variable se considera redundante")
    p.add_argument("--peso-temp", type=float, default=1.0,
                   help="Multiplicador de las variables de temperatura tras "
                        "estandarizar (>1 = más peso). Úsalo solo como análisis de sensibilidad.")
    p.add_argument("--excluir", nargs="*", default=[], help="Indicadores a excluir a mano")
    p.add_argument("--tp-modo", choices=["auto", "mensual", "diario"], default="auto")
    p.add_argument("--incluir-altitud", action="store_true",
                   help="Agrega altitud (variable 'z' del NetCDF). El relieve entrará "
                        "por construcción: declararlo al interpretar.")
    p.add_argument("--limites-chile", type=Path, default=None,
                   help="Shapefile/GeoJSON de Chile (requiere geopandas)")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args.salida.mkdir(parents=True, exist_ok=True)

    # Lectura y preparación de los datos
    ds = leer_netcdf(args.netcdf)
    tiempo = pd.DatetimeIndex(ds["tiempo"].values)
    validar_periodo(tiempo)
    lat, lon = ds["lat"].to_numpy(), ds["lon"].to_numpy()
    orden = ("tiempo", "lat", "lon")
    arr = {v: ds[v].transpose(*orden).to_numpy().astype("float64")
           for v in ("t2m", "tp", "swvl1", "swvl2")}
    log.info("Periodo %s a %s | malla %d x %d", tiempo.min().date(),
             tiempo.max().date(), len(lat), len(lon))

    # Cálculo de indicadores climáticos
    tp_mm = precip_mensual_mm(arr["tp"], tiempo, args.tp_modo)
    ind = calcular_indicadores(arr["t2m"], tp_mm, arr["swvl1"], arr["swvl2"])
    candidatas = list(CANDIDATAS)
    if args.incluir_altitud:
        if "z" not in ds:
            raise KeyError("--incluir-altitud requiere la variable 'z' (geopotencial).")
        z = ds["z"]
        if "tiempo" in z.dims:
            z = z.isel(tiempo=0)
        ind["altitud_m"] = z.transpose("lat", "lon").to_numpy().astype("float64") / 9.80665
        candidatas.append("altitud_m")

    area = areas_pixel_km2(lat, lon)
    pila = np.stack([ind[n] for n in candidatas], axis=-1)
    valido = np.isfinite(pila).all(axis=-1)  # Conservar píxeles con todos los indicadores disponibles.
    filas, cols = np.where(valido)
    if len(filas) < 1000:
        raise ValueError("Muy pocos píxeles válidos; revisa el archivo.")
    tabla = pd.DataFrame(pila[valido], columns=candidatas)
    tabla["lat"], tabla["lon"] = lat[filas], lon[cols]
    tabla["area_km2"] = area[filas, cols]
    # Se recupera la precipitación en mm para describir los grupos; no se usa en K-means.
    tabla["precip_anual_mm"] = np.expm1(tabla["log_precip_anual"])
    log.info("Píxeles válidos: %d", len(tabla))

    # Revisión de correlaciones y selección de indicadores
    corr = tabla[candidatas].corr()
    corr.to_csv(args.salida / "correlacion_candidatas.csv")
    grafico_correlacion(corr, args.salida / "correlacion_candidatas.png")
    base = [c for c in candidatas if c not in args.excluir]
    variables, descartadas = filtrar_redundantes(tabla[base], args.umbral_corr)
    for v, info in descartadas.items():
        log.info("Descartada '%s' (r=%.2f con '%s')", v, info["r"], info["redundante_con"])
    log.info("Variables usadas: %s", variables)

    # Escalado de variables y ponderación por superficie
    # Se normalizan los pesos para que su promedio sea igual a uno.
    w = tabla["area_km2"].to_numpy()
    w = w / w.mean()
    # El escalado evita que una variable domine las distancias solo por
    # estar medida en una escala numérica mayor que las demás.
    X = StandardScaler().fit(tabla[variables], sample_weight=w).transform(tabla[variables])
    cols_temp = [i for i, v in enumerate(variables) if v.startswith("temp_")]
    if args.peso_temp != 1.0:
        X[:, cols_temp] *= args.peso_temp
        log.warning("peso-temp=%.2f: análisis de sensibilidad, NO es una corrección.",
                    args.peso_temp)

    # PCA para explorar la estructura de los indicadores
    # El agrupamiento se ajusta con los indicadores originales escalados.
    # PCA se utiliza para estudiar la varianza y visualizar los datos en 2D.
    pca = PCA(random_state=args.semilla).fit(X)
    pd.DataFrame(pca.components_.T, index=variables,
                 columns=[f"PC{i+1}" for i in range(len(variables))]
                 ).to_csv(args.salida / "pca_cargas.csv")
    pd.Series(pca.explained_variance_ratio_, name="varianza_explicada"
              ).to_csv(args.salida / "pca_varianza.csv")
    log.info("Varianza explicada PCA: %s", np.round(pca.explained_variance_ratio_, 3))
    comp = pca.transform(X)[:, :2]

    # Comparación de distintas cantidades de grupos
    if not args.sin_barrido:
        barrido = barrido_k(X, w, range(args.k_min, args.k_max + 1), args.semilla)
        barrido.to_csv(args.salida / "barrido_k.csv", index=False)
        grafico_barrido(barrido, args.salida / "barrido_k.png")

    # Ajuste del modelo con el K seleccionado
    # Se prueban varios puntos de partida para reducir la dependencia de la inicialización.
    modelo = KMeans(args.k, n_init=30, random_state=args.semilla).fit(X, sample_weight=w)
    tabla["cluster"] = reordenar_por_temperatura(
        modelo.labels_, tabla["temp_media_c"].to_numpy(), w)
    tabla["PC1"], tabla["PC2"] = comp[:, 0], comp[:, 1]

    # Evaluación de la partición obtenida
    rng = np.random.default_rng(args.semilla)
    idx = rng.choice(len(X), size=min(10_000, len(X)), replace=False)
    lab = tabla["cluster"].to_numpy()
    metricas = {
        "silhouette": float(silhouette_score(X[idx], lab[idx])),
        "davies_bouldin": float(davies_bouldin_score(X[idx], lab[idx])),
        "calinski_harabasz": float(calinski_harabasz_score(X[idx], lab[idx])),
    }
    log.info("Métricas: %s", {k: round(v, 3) for k, v in metricas.items()})

    # Resumen e interpretación de los grupos
    todas = [c for c in candidatas]
    resumen, perfil_z = perfiles(tabla, todas)
    etiquetas = {int(r.cluster): etiqueta_descriptiva(
        r.temp_c_mediana, r.precip_mm_mediana, r.cv_mediana) for r in resumen.itertuples()}
    nombres = {c: f"{c} · {e}" for c, e in etiquetas.items()}
    resumen["etiqueta"] = resumen["cluster"].map(etiquetas)
    resumen.to_csv(args.salida / "perfil_clusters.csv", index=False)
    perfil_z.to_csv(args.salida / "perfil_estandarizado.csv")
    print("\n", resumen[["cluster", "etiqueta", "pct_area", "temp_c_mediana",
                         "temp_c_p10", "temp_c_p90", "precip_mm_mediana"]].round(2).to_string(index=False))

    # Mapas y gráficos de resultados
    mc = np.full((len(lat), len(lon)), np.nan)
    mc[filas, cols] = tabla["cluster"].to_numpy()
    etiq = [f"{c}: {e}" for c, e in etiquetas.items()]
    mapa(mc, lon, lat, f"K-means exploratorio (K={args.k}, {tiempo.min().year})",
         args.salida / "mapa_clusters.png", discreto=args.k, etiquetas=etiq)
    mapa(ind["temp_media_c"], lon, lat, "Temperatura media anual (°C)",
         args.salida / "mapa_temperatura.png", cmap="coolwarm")
    mapa(np.expm1(ind["log_precip_anual"]), lon, lat, "Precipitación anual (mm)",
         args.salida / "mapa_precipitacion.png", cmap="Blues")
    grafico_perfil_z(perfil_z, nombres, args.salida / "perfil_clusters.png")

    sub = rng.choice(len(tabla), size=min(20_000, len(tabla)), replace=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    for c in sorted(tabla["cluster"].unique()):
        s = sub[lab[sub] == c]
        ax.scatter(tabla["PC1"].to_numpy()[s], tabla["PC2"].to_numpy()[s],
                   s=5, alpha=0.4, label=nombres[c])
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.legend(fontsize=8, markerscale=3)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.salida / "pca_clusters.png", dpi=160)
    plt.close(fig)

    # Resultados para Chile
    chile = seleccionar_chile(tabla, args.limites_chile)
    if chile.empty:
        log.warning("Sin píxeles en la selección de Chile.")
    else:
        res_chile, _ = perfiles(chile, todas)
        res_chile.to_csv(args.salida / "perfil_chile.csv", index=False)
        log.info("Grupos presentes en Chile: %s", sorted(chile["cluster"].unique()))

    # Exportación de resultados y configuración del análisis
    tabla.drop(columns=["PC1", "PC2"]).to_csv(args.salida / "pixeles_clasificados.csv", index=False)
    meta = {
        "archivo": str(args.netcdf), "periodo": [str(tiempo.min().date()), str(tiempo.max().date())],
        "n_pixeles": int(len(tabla)), "k": args.k, "semilla": args.semilla,
        "variables_usadas": variables, "variables_descartadas": descartadas,
        "umbral_corr": args.umbral_corr, "peso_temp": args.peso_temp,
        "tp_modo": args.tp_modo, "metricas": metricas,
        "varianza_pca": pca.explained_variance_ratio_.tolist(),
        "versiones": {"python": platform.python_version(), "numpy": np.__version__,
                      "pandas": pd.__version__, "sklearn": sklearn.__version__,
                      "xarray": xr.__version__},
        "advertencia": "Un solo año no establece una climatología; los grupos son exploratorios.",
    }
    (args.salida / "metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    log.info("Listo. Resultados en %s", args.salida.resolve())


if __name__ == "__main__":
    main()
