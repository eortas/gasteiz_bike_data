"""Acceso compartido al dataset de features del modelo.

El CSV de features crecía a diario hasta rondar los 100 MB, que es el límite duro
de GitHub por archivo. Por eso guardamos las features en Parquet comprimido y
particionado por mes (igual que el histórico de `datos/`): cada noche solo cambia
el mes en curso y cada archivo pesa unos pocos MB. El CSV antiguo se mantiene
únicamente como respaldo para entornos locales que todavía lo tengan generado.
"""

import glob
import os

import pandas as pd

DIRECTORIO_FEATURES = 'features'
_FICHERO_PARQUET_HEREDADO = 'features_historico.parquet'
_FICHERO_CSV_HEREDADO = 'features_historico.csv'


def particiones_features(ruta_base=''):
    """Devolvemos las particiones mensuales ordenadas cronológicamente."""
    patron = os.path.join(ruta_base, DIRECTORIO_FEATURES, 'features_*.parquet')
    return sorted(glob.glob(patron))


def cargar_features(ruta_base=''):
    """Cargamos todas las particiones mensuales o el artefacto heredado si no hay."""
    particiones = particiones_features(ruta_base)
    if particiones:
        df = pd.concat((pd.read_parquet(particion) for particion in particiones),
                       ignore_index=True)
    else:
        ruta_parquet = os.path.join(ruta_base, _FICHERO_PARQUET_HEREDADO)
        ruta_csv = os.path.join(ruta_base, _FICHERO_CSV_HEREDADO)
        if os.path.exists(ruta_parquet):
            df = pd.read_parquet(ruta_parquet)
        else:
            df = pd.read_csv(ruta_csv)

    # En Parquet conservamos las columnas de texto como categoría; las devolvemos
    # como texto para que el resto de scripts reciba el mismo tipo que con el CSV.
    for columna in df.select_dtypes(include='category').columns:
        df[columna] = df[columna].astype(str)
    return df
