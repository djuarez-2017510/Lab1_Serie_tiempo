import pandas as pd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
import os
import warnings
warnings.filterwarnings("ignore")


# 0. CONFIGURACIÓN INICIAL Y CARGA DE DATOS
# =====================================================================

carpeta_graficas = 'graficas'
carpeta_datos = 'datos_procesados'
os.makedirs(carpeta_graficas, exist_ok=True)
os.makedirs(carpeta_datos, exist_ok=True)
print(f"Carpetas '{carpeta_graficas}' y '{carpeta_datos}' listas.")

file_path = "Laboratorio 1. Series de Tiempo 2026 - Base_Migracion_2009-2026jun.xlsx"
print("Cargando datos...")
df = pd.read_excel(file_path, sheet_name='Datos')

# Filtrar para comparar consistentemente 
df_filtered = df[df['Tipo de Viajero'].isin(['Turista', 'Excursionista'])].copy()
df_filtered['Fecha'] = pd.to_datetime(df_filtered['Año'].astype(str) + '-' + 
                                      df_filtered['Mes cod'].astype(str).str.zfill(2) + '-01')

print("\n--- 1. ANÁLISIS EXPLORATORIO GENERAL (NULOS Y ESTADÍSTICAS) ---")
print("Valores nulos por columna:\n", df_filtered.isna().sum())
print("\nValores duplicados totales:", df_filtered.duplicated().sum())
print("\nEstadísticas descriptivas (Viajeros):\n", df_filtered['Viajero'].describe().apply(lambda x: format(x, 'f')))

# 1. ANÁLISIS EXPLORATORIO VISUAL

print("\nGenerando gráficas exploratorias (01 al 05)...")

# 01. Detección de valores atípicos (Boxplot)
plt.figure(figsize=(10, 4))
sns.boxplot(x=df_filtered['Viajero'], color='lightblue')
plt.title('Distribución de Cantidad de Viajeros (Detección de Atípicos)')
plt.xlabel('Cantidad de Viajeros')
plt.tight_layout()
plt.savefig(os.path.join(carpeta_graficas, '01_distribucion_atipicos.png')) 
plt.close()

# 02. Top 10 Países
top_paises = df_filtered.groupby('País')['Viajero'].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(12, 5))
top_paises.plot(kind='bar', color='teal')
plt.title('Top 10 Países con Mayor Cantidad de Viajeros (Acumulado)')
plt.ylabel('Total de Viajeros')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(carpeta_graficas, '02_top_10_paises.png')) 
plt.close()

# 03. Regiones con mayor cantidad de viajeros
top_regiones = df_filtered.groupby('Región dos')['Viajero'].sum().sort_values(ascending=False)
plt.figure(figsize=(12, 5))
top_regiones.plot(kind='bar', color='purple')
plt.title('Regiones con Mayor Cantidad de Viajeros')
plt.ylabel('Total de Viajeros')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(carpeta_graficas, '03_top_regiones.png')) 
plt.close()

# 04. Vías de ingreso y fronteras más utilizadas
vias = df_filtered.groupby('Vía')['Viajero'].sum().sort_values(ascending=False)
fronteras = df_filtered.groupby('Frontera')['Viajero'].sum().sort_values(ascending=False).head(10)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
vias.plot(kind='pie', autopct='%1.1f%%', ax=axes[0], startangle=90, colors=['#ff9999','#66b3ff','#99ff99'])
axes[0].set_title('Distribución por Vía de Ingreso')
axes[0].set_ylabel('')
fronteras.plot(kind='bar', ax=axes[1], color='orange')
axes[1].set_title('Top 10 Fronteras más Utilizadas')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(carpeta_graficas, '04_vias_y_fronteras.png')) 
plt.close()

# 05. Comportamiento temporal general
temporal = df_filtered.groupby('Fecha')['Viajero'].sum().reset_index()
plt.figure(figsize=(14, 5))
plt.plot(temporal['Fecha'], temporal['Viajero'], color='blue')
plt.title('Comportamiento Temporal del Número de Viajeros (Turistas + Excursionistas)')
plt.xlabel('Fecha')
plt.ylabel('Total de Viajeros')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(carpeta_graficas, '05_comportamiento_temporal.png')) 
plt.close()

# 2. DIVISIÓN DEL CONJUNTO DE DATOS (70% Train / 30% Test)
# =====================================================================
df_filtered = df_filtered.sort_values('Fecha')
fechas_unicas = sorted(df_filtered['Fecha'].unique())
split_idx = int(len(fechas_unicas) * 0.7)
fecha_corte = fechas_unicas[split_idx]

train_df = df_filtered[df_filtered['Fecha'] < fecha_corte].copy()
test_df = df_filtered[df_filtered['Fecha'] >= fecha_corte].copy()

print(f"\n--- 2. DIVISIÓN DEL DATASET ---")
print(f"Fecha de corte temporal: {fecha_corte.strftime('%Y-%m-%d')}")
print(f"Meses en Entrenamiento: {len(train_df['Fecha'].unique())} (70%)")
print(f"Meses en Prueba: {len(test_df['Fecha'].unique())} (30%)")


# 3. CONSTRUCCIÓN DE LAS SERIES DE TIEMPO
# =====================================================================
print("\n--- 3. CONSTRUYENDO SERIES DE TIEMPO ---")

def construir_serie(df_base, filtro_columna=None, filtro_valor=None):
    if filtro_columna and filtro_valor:
        temp_df = df_base[df_base[filtro_columna] == filtro_valor]
    else:
        temp_df = df_base
    return temp_df.groupby('Fecha')['Viajero'].sum().resample('MS').sum().fillna(0)

# a. Serie Obligatoria: Total
ts_train_total = construir_serie(train_df)
ts_test_total = construir_serie(test_df)

# b. Categoría 1: Vías de Ingreso
ts_train_aerea = construir_serie(train_df, 'Vía', 'Aérea')
ts_train_terrestre = construir_serie(train_df, 'Vía', 'Terrestre')
ts_train_maritima = construir_serie(train_df, 'Vía', 'Marítima')

ts_test_aerea = construir_serie(test_df, 'Vía', 'Aérea')
ts_test_terrestre = construir_serie(test_df, 'Vía', 'Terrestre')
ts_test_maritima = construir_serie(test_df, 'Vía', 'Marítima')

# c. Categoría 2: Top 3 Países
top3_paises = train_df.groupby('País')['Viajero'].sum().nlargest(3).index.tolist()
print(f"Top 3 Países identificados para las series: {top3_paises}")

ts_train_p1 = construir_serie(train_df, 'País', top3_paises[0])
ts_train_p2 = construir_serie(train_df, 'País', top3_paises[1])
ts_train_p3 = construir_serie(train_df, 'País', top3_paises[2])

ts_test_p1 = construir_serie(test_df, 'País', top3_paises[0])
ts_test_p2 = construir_serie(test_df, 'País', top3_paises[1])
ts_test_p3 = construir_serie(test_df, 'País', top3_paises[2])


# 3. EXPORTACIÓN 
# =====================================================================
df_train_export = pd.DataFrame({
    'Total_Viajeros': ts_train_total,
    'Via_Aerea': ts_train_aerea,
    'Via_Terrestre': ts_train_terrestre,
    'Via_Maritima': ts_train_maritima,
    f'Pais_{top3_paises[0]}': ts_train_p1,
    f'Pais_{top3_paises[1]}': ts_train_p2,
    f'Pais_{top3_paises[2]}': ts_train_p3
})

df_test_export = pd.DataFrame({
    'Total_Viajeros': ts_test_total,
    'Via_Aerea': ts_test_aerea,
    'Via_Terrestre': ts_test_terrestre,
    'Via_Maritima': ts_test_maritima,
    f'Pais_{top3_paises[0]}': ts_test_p1,
    f'Pais_{top3_paises[1]}': ts_test_p2,
    f'Pais_{top3_paises[2]}': ts_test_p3
})

df_train_export.to_csv(os.path.join(carpeta_datos, 'train_series.csv'))
df_test_export.to_csv(os.path.join(carpeta_datos, 'test_series.csv'))
print(f"Archivos CSV exportados con éxito en la carpeta '{carpeta_datos}'.")


# 3. GRÁFICOS DE ANÁLISIS DE SERIES
# =====================================================================
def analizar_serie_tiempo(ts, nombre_serie, sufijo_archivo):
    print(f"\nGenerando gráficos de análisis para: {nombre_serie}...")
    
    # 1. Gráfico de la serie
    plt.figure(figsize=(12, 4))
    plt.plot(ts.index, ts.values, color='darkred')
    plt.title(f'Serie de Tiempo (Entrenamiento): {nombre_serie}')
    plt.xlabel('Fecha')
    plt.ylabel('Viajeros')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(carpeta_graficas, f'06_serie_{sufijo_archivo}.png')) 
    plt.close()
    
    # 2. Descomposición
    descomposicion = seasonal_decompose(ts, model='additive', period=12)
    fig = descomposicion.plot()
    fig.set_size_inches(12, 8)
    plt.tight_layout()
    fig.savefig(os.path.join(carpeta_graficas, f'07_descomposicion_{sufijo_archivo}.png')) 
    plt.close()
    
    # 3. Gráfico de Autocorrelación (ACF)
    plt.figure(figsize=(10, 4))
    plot_acf(ts, lags=40, ax=plt.gca(), color='navy')
    plt.title(f'Función de Autocorrelación (ACF) - {nombre_serie}')
    plt.tight_layout()
    plt.savefig(os.path.join(carpeta_graficas, f'08_acf_{sufijo_archivo}.png')) 
    plt.close()
    
    # 4. Prueba ADF 
    adf_result = adfuller(ts.dropna())
    print(f"-> {nombre_serie} | Estadístico ADF: {adf_result[0]:.4f} | p-value: {adf_result[1]:.4f}")

analizar_serie_tiempo(df_train_export['Total_Viajeros'], "Total Mensual de Viajeros", "total_mensual")
analizar_serie_tiempo(df_train_export['Via_Aerea'], "Ingreso por Vía Aérea", "via_aerea")

print("\nProceso finalizado Todas las gráficas y CSVs han sido generados exitosamente.")

# INCISO 4 - ANÁLISIS DE CADA SERIE
# =====================================================================

CARPETA = carpeta_graficas
CARPETA_DATOS = carpeta_datos

# ---- Imports adicionales requeridos por el inciso 4 ----
import numpy as np
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import kpss
from statsmodels.graphics.tsaplots import plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy import stats
try:
    import pmdarima as pm
    HAY_PM = True
except Exception:
    HAY_PM = False

os.makedirs('resultados_inciso4', exist_ok=True)

def slug(nombre):
    return (nombre.replace(' ', '_').replace('/', '_')
            .replace('á', 'a').replace('é', 'e').replace('í', 'i')
            .replace('ó', 'o').replace('ú', 'u'))

# ---- El inciso 4 usa las series ya construidas en memoria (df_train_export /
#      df_test_export). Se renombran a train / test para el resto del código. ----
train = df_train_export.copy()
test = df_test_export.copy()
train.index.freq = 'MS'
test.index.freq = 'MS'
SERIES = list(train.columns)
print("Series para el inciso 4:", SERIES)
print(f"Train: {train.index.min():%Y-%m} a {train.index.max():%Y-%m} ({len(train)} meses)")
print(f"Test : {test.index.min():%Y-%m} a {test.index.max():%Y-%m} ({len(test)} meses)\n")


# =====================================================================
# FUNCIONES AUXILIARES
# =====================================================================
def fuerza_componentes(s, period=12):
    stl = STL(s, period=period, robust=True).fit()
    var_r = np.var(stl.resid)
    Ft = max(0.0, 1 - var_r / np.var(stl.trend + stl.resid))
    Fs = max(0.0, 1 - var_r / np.var(stl.seasonal + stl.resid))
    return stl, Ft, Fs

def test_estacionariedad(s):
    adf = adfuller(s.dropna(), autolag='AIC')
    try:
        kp = kpss(s.dropna(), regression='c', nlags='auto')
        kpss_p = kp[1]
    except Exception:
        kpss_p = np.nan
    return adf[0], adf[1], kpss_p

def elegir_d(y, maxd=2, alpha=0.05):
    if HAY_PM:
        return int(pm.arima.ndiffs(y, test='adf', max_d=maxd))
    d, x = 0, y.copy()
    while d < maxd and adfuller(x.dropna())[1] > alpha:
        x = x.diff().dropna(); d += 1
    return d

def elegir_D(y, m=12):
    if HAY_PM:
        return int(pm.arima.nsdiffs(y, m=m, max_D=1))
    from statsmodels.tsa.stattools import acf
    x = y.diff().dropna()
    return int(len(x) > m + 2 and acf(x, nlags=m)[m] > 0.3)


# =====================================================================
# ANÁLISIS COMPLETO DE UNA SERIE (incisos 4.a a 4.k)
# =====================================================================
def analizar(nombre, s_train_raw, s_test_raw):
    print("\n" + "=" * 78)
    print(f"SERIE: {nombre}")
    print("=" * 78)
    R = {'serie': nombre}
    sl = slug(nombre)

    # Limpiar: quedarnos con los meses realmente observados (sin relleno post-muerte)
    tr = s_train_raw.dropna()
    tr = tr[tr.index <= tr[tr > 0].index.max()] if (tr > 0).any() else tr
    te = s_test_raw.dropna()

    # --- Detección de truncamiento y elección del esquema de evaluación ---
    caso = 'normal'
    if len(te) < 12:  # test inservible (p.ej. Marítima): split interno de su período
        caso = 'truncada_sin_test'
        n_int = int(round(len(tr) * 0.70))
        train_s, test_s = tr.iloc[:n_int], tr.iloc[n_int:]
        nota = ("Serie truncada por cambio de fuente: no tiene datos en el periodo de "
                "prueba del grupo. Se analiza y modela en su periodo disponible "
                f"({tr.index.min():%Y-%m} a {tr.index.max():%Y-%m}) con un split interno 70/30.")
    elif len(te) < len(s_test_raw) * 0.6:  # test parcial (p.ej. Guatemala)
        caso = 'test_parcial'
        train_s, test_s = tr, te
        nota = ("Serie con test PARCIAL: la fuente deja de reportar esta categoria a partir "
                f"de {te.index.max():%Y-%m}. Se entrena normal y las metricas se calculan solo "
                f"sobre los {len(te)} meses reales del test.")
    else:
        train_s, test_s = tr, te
        nota = ""
    R['caso'] = caso
    if nota:
        print("  [NOTA] " + nota)
    R['nota'] = nota

    # ---------- 4.a Inicio, fin, frecuencia ----------
    R['inicio'] = f"{s_train_raw.dropna().index.min():%Y-%m}"
    R['fin'] = f"{(te.index.max() if len(te) else train_s.index.max()):%Y-%m}"
    R['frecuencia'] = 'Mensual (12 obs/año)'
    R['n_train'] = len(train_s); R['n_test'] = len(test_s)
    print(f"  4.a  inicio={R['inicio']}  fin={R['fin']}  frecuencia=mensual  "
          f"(train={len(train_s)}, test={len(test_s)})")

    # ---------- 4.b Gráfico de la serie ----------
    plt.figure(figsize=(13, 4))
    plt.plot(train_s.index, train_s.values, color='steelblue', label='Entrenamiento')
    if len(test_s):
        plt.plot(test_s.index, test_s.values, color='darkorange', label='Prueba')
    plt.title(f'4.b Serie de tiempo — {nombre}')
    plt.xlabel('Fecha'); plt.ylabel('Viajeros'); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(os.path.join(CARPETA, f'09_serie_{sl}.png')); plt.close()

    # ---------- 4.c Descomposición + estacionariedad (discusión) ----------
    stl, Ft, Fs = fuerza_componentes(train_s)
    R['F_tendencia'], R['F_estacional'] = round(Ft, 3), round(Fs, 3)
    fig, ax = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    ax[0].plot(train_s.index, train_s.values); ax[0].set_ylabel('serie')
    ax[1].plot(stl.trend.index, stl.trend.values, 'C1'); ax[1].set_ylabel('tendencia')
    ax[2].plot(stl.seasonal.index, stl.seasonal.values, 'C2'); ax[2].set_ylabel('estacional')
    ax[3].plot(stl.resid.index, stl.resid.values, 'C7', lw=.8); ax[3].set_ylabel('residuo')
    fig.suptitle(f'4.c Descomposición STL — {nombre} (Ft={Ft:.2f}, Fs={Fs:.2f})')
    plt.tight_layout(); fig.savefig(os.path.join(CARPETA, f'10_stl_{sl}.png')); plt.close()
    print(f"  4.c  fuerza tendencia={Ft:.2f} | fuerza estacional={Fs:.2f}")

    # ---------- 4.d ¿Transformar? (varianza) ----------
    pre = train_s[train_s.index.year <= 2019]
    if len(pre.groupby(pre.index.year)) >= 3:
        ga = pre.groupby(pre.index.year)
        corr_pre = np.corrcoef(ga.mean(), ga.std())[0, 1]
    else:
        corr_pre = np.nan
    lam = stats.boxcox_normmax(train_s.clip(lower=1).values, method='mle')
    usar_log = (not np.isnan(corr_pre) and corr_pre > 0.5) or (abs(lam) < 0.5)
    R['transformacion'] = 'log' if usar_log else 'ninguna'
    R['boxcox_lambda'] = round(float(lam), 2)
    y = np.log(train_s.clip(lower=1)) if usar_log else train_s.copy()
    print(f"  4.d  corr(media,sd) pre-2020={corr_pre:.2f} | Box-Cox λ={lam:.2f} "
          f"→ transformación: {R['transformacion']}")

    # ---------- 4.e Estacionariedad en media (ACF + ADF) ----------
    adf_stat, adf_p, kpss_p = test_estacionariedad(y)
    d = elegir_d(y); D = elegir_D(y)
    R['d'], R['D'] = d, D
    y_dif = y.diff(d).dropna() if d else y.copy()
    if D:
        y_dif = y_dif.diff(12).dropna()
    adf_stat2, adf_p2, _ = test_estacionariedad(y_dif)
    R['ADF_p_nivel'] = round(adf_p, 4); R['ADF_p_dif'] = round(adf_p2, 4)
    print(f"  4.e  ADF nivel p={adf_p:.3f} ({'NO estac.' if adf_p>=.05 else 'estac.'}) | "
          f"KPSS p={kpss_p:.3f} → d={d}, D={D} | ADF tras diferenciar p={adf_p2:.3f}")

    lags_n = min(36, len(y) // 2 - 1)
    lags_d = min(36, len(y_dif) // 2 - 1)
    fig, ax = plt.subplots(2, 2, figsize=(13, 6))
    plot_acf(y, lags=lags_n, ax=ax[0, 0]); ax[0, 0].set_title(f'ACF nivel — {nombre}')
    plot_pacf(y, lags=lags_n, ax=ax[0, 1], method='ywm'); ax[0, 1].set_title('PACF nivel')
    plot_acf(y_dif, lags=lags_d, ax=ax[1, 0]); ax[1, 0].set_title(f'ACF tras d={d}, D={D}')
    plot_pacf(y_dif, lags=lags_d, ax=ax[1, 1], method='ywm'); ax[1, 1].set_title('PACF diferenciada')
    plt.tight_layout(); fig.savefig(os.path.join(CARPETA, f'11_acf_pacf_{sl}.png')); plt.close()

    # ---------- 4.f Elegir p, q, d (auto_arima como referencia) ----------
    if HAY_PM:
        auto = pm.auto_arima(y, seasonal=True, m=12, d=d, D=D,
                             start_p=0, start_q=0, max_p=3, max_q=3, max_P=2, max_Q=2,
                             stepwise=True, suppress_warnings=True, error_action='ignore',
                             information_criterion='aic')
        orden_auto = (auto.order, auto.seasonal_order)
    else:
        orden_auto = ((1, d, 1), (1, D, 1, 12))
    R['auto_arima'] = f"SARIMA{orden_auto[0]}{orden_auto[1]}"
    print(f"  4.f  auto_arima propone: {R['auto_arima']}")

    # ---------- 4.g Varios ARIMA → mejor por AIC/BIC + residuos ----------
    candidatos = [orden_auto,
                  ((1, d, 1), (1, D, 1, 12)),
                  ((0, d, 1), (0, D, 1, 12)),
                  ((1, d, 0), (1, D, 0, 12)),
                  ((2, d, 1), (1, D, 1, 12))]
    vistos, filas, ajustados = set(), [], {}
    for order, sorder in candidatos:
        key = (order, sorder)
        if key in vistos:
            continue
        vistos.add(key)
        try:
            m = ARIMA(y, order=order, seasonal_order=sorder,
                      enforce_stationarity=False, enforce_invertibility=False).fit()
            k0 = max(order[0], sorder[0] * 12)
            lb = acorr_ljungbox(m.resid[k0:], lags=[12], return_df=True)['lb_pvalue'].iloc[0]
            nm = f"SARIMA{order}{sorder}"
            filas.append({'modelo': nm, 'AIC': round(m.aic, 1), 'BIC': round(m.bic, 1),
                          'LjungBox_p': round(lb, 3)})
            ajustados[nm] = m
        except Exception:
            pass
    tabla_arima = pd.DataFrame(filas).sort_values('AIC').reset_index(drop=True)
    R['tabla_arima'] = tabla_arima
    # Selección: entre los modelos cuyos residuos son ruido blanco (Ljung-Box p>0.05)
    # se toma el de menor AIC. Si ninguno pasa, se toma el de menor AIC y se avisa.
    validos = tabla_arima[tabla_arima['LjungBox_p'] > 0.05]
    if len(validos):
        fila_mejor = validos.iloc[0]
        R['residuos_ok'] = True
    else:
        fila_mejor = tabla_arima.iloc[0]
        R['residuos_ok'] = False
    mejor_nm = fila_mejor['modelo']
    mejor = ajustados[mejor_nm]
    R['mejor_arima'] = mejor_nm
    R['AIC'] = fila_mejor['AIC']; R['BIC'] = fila_mejor['BIC']
    aviso_res = "" if R['residuos_ok'] else "  [!] ningún ARIMA logró residuos ruido blanco; se usa el de menor AIC"
    print(f"  4.g  ARIMA evaluados: {len(tabla_arima)} | mejor (residuos OK + menor AIC) → "
          f"{mejor_nm} (AIC={R['AIC']}, LjungBox p={fila_mejor['LjungBox_p']}){aviso_res}")

    mejor.plot_diagnostics(figsize=(12, 7))
    plt.suptitle(f'4.g Residuos del mejor ARIMA — {mejor_nm} — {nombre}')
    plt.tight_layout(); plt.savefig(os.path.join(CARPETA, f'12_residuos_{sl}.png')); plt.close()

    # ---------- 4.h Modelos alternativos + 4.i predicción sobre el test ----------
    h = len(test_s)
    inv = (lambda v: np.exp(v)) if usar_log else (lambda v: v)
    pred = {mejor_nm: pd.Series(inv(np.asarray(mejor.forecast(h))), index=test_s.index)}

    trp = train_s.clip(lower=1)
    for etq, seas in [('Holt-Winters aditivo', 'add'), ('Holt-Winters multiplicativo', 'mul')]:
        try:
            hw = ExponentialSmoothing(trp, trend='add', seasonal=seas, seasonal_periods=12,
                                      initialization_method='estimated').fit()
            pred[etq] = pd.Series(np.asarray(hw.forecast(h)), index=test_s.index)
        except Exception:
            pass
    try:
        ses = SimpleExpSmoothing(train_s, initialization_method='estimated').fit()
        pred['Suavizamiento exp. simple'] = pd.Series(np.asarray(ses.forecast(h)), index=test_s.index)
    except Exception:
        pass
    pred['Seasonal naive'] = pd.Series(
        [train_s.iloc[-12 + (i % 12)] for i in range(h)], index=test_s.index)
    try:
        from prophet import Prophet
        pdf = pd.DataFrame({'ds': train_s.index, 'y': train_s.values})
        pr = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                     daily_seasonality=False, seasonality_mode='multiplicative')
        pr.fit(pdf)
        fut = pr.make_future_dataframe(periods=h, freq='MS')
        pred['Prophet'] = pd.Series(pr.predict(fut)['yhat'].values[-h:], index=test_s.index)
    except Exception as e:
        print("     (Prophet no disponible:", e, ")")

    # ---------- 4.j Métricas MAE / RMSE (+ AIC/BIC para ARIMA) ----------
    met = []
    yt = test_s.values
    for nm, pr_ in pred.items():
        pv = pr_.values
        met.append({'modelo': nm,
                    'MAE': mean_absolute_error(yt, pv),
                    'RMSE': np.sqrt(mean_squared_error(yt, pv)),
                    'MAPE_%': float(np.mean(np.abs((yt - pv) / np.where(yt == 0, np.nan, yt))) * 100),
                    'AIC': R['AIC'] if nm == mejor_nm else np.nan,
                    'BIC': R['BIC'] if nm == mejor_nm else np.nan})
    tabla_met = pd.DataFrame(met).sort_values('RMSE').reset_index(drop=True)
    R['tabla_metricas'] = tabla_met
    R['mejor_modelo'] = tabla_met.iloc[0]['modelo']
    R['RMSE_mejor'] = round(tabla_met.iloc[0]['RMSE'], 1)
    R['MAPE_mejor'] = round(tabla_met.iloc[0]['MAPE_%'], 1)
    print(f"  4.h-j Modelos comparados: {len(tabla_met)} | 4.k mejor por RMSE → "
          f"{R['mejor_modelo']} (RMSE={R['RMSE_mejor']}, MAPE={R['MAPE_mejor']}%)")

    # ---------- 4.i Gráfico de la predicción del mejor modelo (y de los principales)
    plt.figure(figsize=(13, 4.8))
    plt.plot(train_s.index, train_s.values, color='steelblue', label='Entrenamiento')
    plt.plot(test_s.index, test_s.values, color='black', lw=2, label='Real (test)')
    for nm in [R['mejor_modelo'], mejor_nm]:
        if nm in pred:
            plt.plot(pred[nm].index, pred[nm].values, ls='--', lw=1.4, label=nm)
    plt.title(f'4.i Predicción sobre el test — {nombre} (mejor: {R["mejor_modelo"]})')
    plt.legend(fontsize=8); plt.grid(True)
    plt.tight_layout(); plt.savefig(os.path.join(CARPETA, f'13_prediccion_{sl}.png')); plt.close()

    return R


# =====================================================================
# EJECUCIÓN PARA LAS 7 SERIES
# =====================================================================
resultados = {}
for col in SERIES:
    resultados[col] = analizar(col, train[col], test[col])

# =====================================================================
# RESÚMENES PARA EL INFORME
# =====================================================================
resumen = pd.DataFrame([{
    'serie': R['serie'], 'inicio': R['inicio'], 'fin': R['fin'],
    'caso': R['caso'], 'transformacion': R['transformacion'],
    'd': R['d'], 'D': R['D'], 'F_tendencia': R['F_tendencia'], 'F_estacional': R['F_estacional'],
    'mejor_ARIMA': R['mejor_arima'], 'AIC': R['AIC'], 'BIC': R['BIC'],
    'mejor_modelo': R['mejor_modelo'], 'RMSE_test': R['RMSE_mejor'], 'MAPE_test_%': R['MAPE_mejor'],
} for R in resultados.values()]).set_index('serie')

print("\n" + "=" * 78)
print("RESUMEN GENERAL DEL INCISO 4 (todas las series)")
print("=" * 78)
print(resumen.to_string())
resumen.to_csv('resultados_inciso4/resumen_inciso4.csv')

# Tablas detalladas por serie (ARIMA y métricas) en un solo archivo de texto
with open('resultados_inciso4/detalle_por_serie.txt', 'w', encoding='utf-8') as f:
    for R in resultados.values():
        f.write("=" * 78 + f"\nSERIE: {R['serie']}\n" + "=" * 78 + "\n")
        if R['nota']:
            f.write("NOTA: " + R['nota'] + "\n")
        f.write(f"\n4.a inicio={R['inicio']} fin={R['fin']} frecuencia={R['frecuencia']}\n")
        f.write(f"4.c Ft={R['F_tendencia']} Fs={R['F_estacional']}\n")
        f.write(f"4.d transformacion={R['transformacion']} (Box-Cox λ={R['boxcox_lambda']})\n")
        f.write(f"4.e d={R['d']} D={R['D']} | ADF nivel p={R['ADF_p_nivel']} → dif p={R['ADF_p_dif']}\n")
        f.write(f"4.f auto_arima={R['auto_arima']}\n")
        f.write("\n4.g Modelos ARIMA evaluados:\n")
        f.write(R['tabla_arima'].to_string(index=False) + "\n")
        f.write(f"    Mejor ARIMA por AIC: {R['mejor_arima']}\n")
        f.write("\n4.h-4.j Comparacion de modelos sobre el test:\n")
        f.write(R['tabla_metricas'].to_string(index=False) + "\n")
        f.write(f"\n4.k MEJOR MODELO: {R['mejor_modelo']} "
                f"(RMSE={R['RMSE_mejor']}, MAPE={R['MAPE_mejor']}%)\n\n")

print("\nArchivos generados:")
print("  - resultados_inciso4/resumen_inciso4.csv    (tabla resumen para el informe)")
print("  - resultados_inciso4/detalle_por_serie.txt  (tablas ARIMA y métricas por serie)")
print(f"  - {CARPETA}/  figuras 09-13 por serie (serie, STL, ACF/PACF, residuos, predicción)")
print("\nInciso 4 finalizado.")


# INCISO 5 - ANÁLISIS COMPARATIVO (Evidencia Estadística)
# =====================================================================
print("\n" + "=" * 78)
print("INCISO 5: ANÁLISIS COMPARATIVO")
print("=" * 78)

# Combinar train y test para el análisis transversal
df_full = pd.concat([train, test])

# 1 y 2. Estacionalidad y Tendencia (Extraído del resumen del Inciso 4)
print("\n--- 1. Mayor Estacionalidad (Fs) y 2. Mayor Tendencia (Ft) ---")
print(resumen[['F_estacional', 'F_tendencia']].sort_values(by='F_estacional', ascending=False))

# 3. Volatilidad (Coeficiente de Variación %: std / media)
print("\n--- 3. Volatilidad (Coeficiente de Variación %) ---")
cv_dict = {}
for col in SERIES:
    mean_val = df_full[col].mean()
    std_val = df_full[col].std()
    cv_dict[col] = (std_val / mean_val) * 100 if mean_val > 0 else np.nan

cv_df = pd.Series(cv_dict).sort_values(ascending=False)
print(cv_df.apply(lambda x: f"{x:.2f}%"))

# 4. Afectación por la Pandemia (% de caída en Abril 2020 vs Promedio Mensual 2019)
print("\n--- 4. Afectación por la Pandemia (Caída Abril 2020 vs Promedio 2019) ---")
drop_dict = {}
df_2019 = df_full[df_full.index.year == 2019]
df_2020_04 = df_full[df_full.index == '2020-04-01']

for col in SERIES:
    avg_2019 = df_2019[col].mean()
    val_2020_04 = df_2020_04[col].values[0] if not df_2020_04.empty else np.nan
    if avg_2019 > 0 and not np.isnan(val_2020_04):
        drop_dict[col] = ((avg_2019 - val_2020_04) / avg_2019) * 100
    else:
        drop_dict[col] = np.nan

drop_df = pd.Series(drop_dict).sort_values(ascending=False)
print(drop_df.apply(lambda x: f"{x:.2f}%"))
print("=" * 78 + "\n")