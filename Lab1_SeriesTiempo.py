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
