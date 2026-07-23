import pandas as pd
import matplotlib
# Esta línea le dice a Python que solo genere las imágenes en segundo plano, sin abrir ventanas
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
import os

# =====================================================================
# 0. CONFIGURACIÓN INICIAL Y CARGA DE DATOS
# =====================================================================

# Crear la carpeta 'graficas' si no existe
carpeta_graficas = 'graficas'
os.makedirs(carpeta_graficas, exist_ok=True)
print(f"Carpeta '{carpeta_graficas}' lista para guardar las imágenes.")

# Ruta del archivo
file_path = "Laboratorio 1. Series de Tiempo 2026 - Base_Migracion_2009-2026jun.xlsx"

# Cargar la hoja de datos
print("Cargando datos...")
df = pd.read_excel(file_path, sheet_name='Datos')

# Filtrar para comparar consistentemente en todo el rango (Turista + Excursionista)
df_filtered = df[df['Tipo de Viajero'].isin(['Turista', 'Excursionista'])].copy()

# Crear una columna de tipo datetime para facilitar el análisis temporal
df_filtered['Fecha'] = pd.to_datetime(df_filtered['Año'].astype(str) + '-' + 
                                      df_filtered['Mes cod'].astype(str).str.zfill(2) + '-01')

print("Datos cargados y filtrados exitosamente. Generando gráficas en segundo plano...\n")

# =====================================================================
# 1. ANÁLISIS EXPLORATORIO GENERAL (EDA)
# =====================================================================

# Detección de valores atípicos (Boxplot)
plt.figure(figsize=(10, 4))
sns.boxplot(x=df_filtered['Viajero'], color='lightblue')
plt.title('Distribución de Cantidad de Viajeros (Detección de Atípicos)')
plt.xlabel('Cantidad de Viajeros')
plt.tight_layout()
plt.savefig(os.path.join(carpeta_graficas, '01_distribucion_atipicos.png')) 
plt.close() # Cierra la figura en memoria

# b. Países con mayor cantidad de viajeros (Top 10)
top_paises = df_filtered.groupby('País')['Viajero'].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(12, 5))
top_paises.plot(kind='bar', color='teal')
plt.title('Top 10 Países con Mayor Cantidad de Viajeros (Acumulado)')
plt.ylabel('Total de Viajeros')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(carpeta_graficas, '02_top_10_paises.png')) 
plt.close()

# c. Regiones con mayor cantidad de viajeros
top_regiones = df_filtered.groupby('Región dos')['Viajero'].sum().sort_values(ascending=False)
plt.figure(figsize=(12, 5))
top_regiones.plot(kind='bar', color='purple')
plt.title('Regiones con Mayor Cantidad de Viajeros')
plt.ylabel('Total de Viajeros')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(carpeta_graficas, '03_top_regiones.png')) 
plt.close()

# d. Vías de ingreso y fronteras más utilizadas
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

# a. Comportamiento temporal general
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


# =====================================================================
# 2. CONSTRUCCIÓN Y ANÁLISIS PRELIMINAR DE SERIES DE TIEMPO
# =====================================================================

# Serie 1: Total mensual de viajeros internacionales
ts_total = df_filtered.groupby('Fecha')['Viajero'].sum()

# Serie 2: Vía de ingreso - Aérea
ts_aerea = df_filtered[df_filtered['Vía'] == 'Aérea'].groupby('Fecha')['Viajero'].sum()

def analizar_serie_tiempo(ts, nombre_serie, sufijo_archivo):
    print(f"Procesando serie: {nombre_serie}...")
    
    # 1. Gráfico de la serie
    plt.figure(figsize=(12, 4))
    plt.plot(ts.index, ts.values, color='darkred')
    plt.title(f'Serie de Tiempo: {nombre_serie}')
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
    print(f"  -> Estadístico ADF: {adf_result[0]:.4f} | p-value: {adf_result[1]:.4f}")

# Ejecutar el análisis
analizar_serie_tiempo(ts_total, "Total Mensual de Viajeros", "total_mensual")
analizar_serie_tiempo(ts_aerea, "Ingreso por Vía Aérea", "via_aerea")
