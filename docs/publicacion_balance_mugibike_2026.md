# Publicaciones divulgativas: Balance del primer año de MugiBIKE y redistribución predictiva

Este documento incluye dos versiones listas para publicar: un **post para LinkedIn** y un **hilo corto (X / Bluesky / Mastodon)**, basados en la nota de prensa municipal del 22/12/2026 y en los 187 días de datos reales recopilados en el proyecto.

---

## Opción A: Post para LinkedIn

Hoy el Ayuntamiento de Vitoria-Gasteiz ha publicado el balance del primer año de MugiBIKE:
- Más de 51.700 desplazamientos (+161% de enero a noviembre).
- Más de 6.400 personas usuarias.
- Disponibilidad media de flota superior al 91%.

Y una frase clave sobre el foco para 2027: consolidar el servicio con la red y los recursos actuales, poniendo especial atención en la distribución de las bicicletas entre las estaciones y la mejora de su disponibilidad.

Llevo 6 meses (187 días y más de 53.000 lecturas cada 5 minutos) analizando los datos públicos en tiempo real de las 12 estaciones de MugiBIKE. Al cruzar la nota de prensa oficial con nuestros datos, aparecen cosas muy interesantes:

1. **La concentración de demanda coincide al milímetro**
   La nota oficial señala a Estación de Autobuses y Plaza de Leizaola como los dos polos principales (31% de movimientos). En nuestros datos encabezan también el ranking (27,1%–27,5% entre ambas), y la nueva estación de Renfe ronda los 3.370 movimientos diurnos, muy cerca de los ~3.000 oficiales.

2. **El corredor Ibaiondo ↔ Leizaola se ve en los flujos horarios**
   Aunque la API no publica viajes origen-destino, en días laborables Ibaiondo vacía bicis de 06:00 a 10:00 mientras Leizaola las absorbe, y de 12:00 a 16:00 el flujo se invierte por completo.

3. **Flota disponible (>91%) no es lo mismo que estación disponible**
   A las 04:00 AM la flota operativa supera el 91% (hasta el 94,8% si quitamos el cierre de La Blanca), con picos de 79 bicis en estaciones en verano.
   Pero en horario diurno (06:00–23:00), una estación promedio pasa el 14,3% del tiempo vacía. En Mendizorroza sube al 28,3% y en Universidad al 19,3%, frente al 6,4% de Obispo Ballester o el 6,8% de Autobuses.

4. **Lo que el Ayuntamiento marca como reto para 2027 ya lo tenemos simulado y funcionando**
   En el proyecto hemos construido un sistema abierto que:
   - Predice el estado de cada estación a 30 minutos vista con LightGBM + meteorología + calendario local (MAE de 0,78 bicis y R² de 0,884).
   - Separa los movimientos de clientes de las intervenciones actuales de la furgoneta.
   - Optimiza rutas multiparada reales sobre OpenStreetMap (OSRM) priorizando estaciones críticas y de alta demanda.

   El resultado sobre 187 días reales, con la misma flota y una sola furgoneta (56% de jornada):
   - Reduce un **12,8%** el tiempo de estaciones inactivas respecto a la operación actual (del 14,66% al 12,79%).
   - Recupera **+707 horas** de estación operativa en medio año.
   - Recorta la indisponibilidad en **Ibaiondo un 42,3%**, en **San Martín un 31,4%** y en **Mendizorroza un 23,3%**.

Con datos abiertos, ciencia de datos y un poco de ingeniería logística se puede sacar mucho más partido a la misma infraestructura urbana sin gastar en más bicis ni más estaciones.

Todo el código, la simulación reproducible y el panel en tiempo real están abiertos en GitHub:
https://github.com/eortas/gasteiz_bike_data

#VitoriaGasteiz #MovilidadSostenible #MugiBIKE #DataScience #MachineLearning #OpenData #SmartCities #MLOps

---

## Opción B: Hilo corto (X / Bluesky / Mastodon)

**1/6**
Hoy el Ayuntamiento de Vitoria-Gasteiz ha publicado el balance del primer año de #MugiBIKE: >51.700 viajes, +161% de crecimiento y >91% de disponibilidad de flota.
Para 2027 marcan un objetivo claro: mejorar la redistribución entre estaciones con los recursos actuales.
Llevo 6 meses midiendo la red cada 5 minutos. Esto dicen los datos 👇

**2/6**
Lo que cuadra con la nota oficial:
- Leizaola y Estación de Autobuses lideran la red (27%–31% de movimientos).
- La estación de Renfe suma ~3.370 movimientos diurnos en nuestros datos (vs. ~3.000 oficiales).
- Ibaiondo y Leizaola muestran un patrón pendular de libro mañana/tarde en laborables.

**3/6**
El matiz clave que no sale en el titular:
Tener >91% de flota disponible (en nuestros datos a las 04:00 AM da 91,4%–94,8%) NO significa que haya bici cuando llegas a tu estación.
De 06:00 a 23:00, la estación media pasa el 14,3% del tiempo vacía:
- Mendizorroza: 28,3% vacía
- Universidad: 19,3% vacía
- Zabalgana: 16,2% vacía
- Autobuses: 6,8% vacía

**4/6**
Además, hay un detalle técnico curioso: el conteo bruto de cambios en la API pública sobreestima los viajes reales (~1,75x) porque entre el 25% y el 30% de los cambios de `availableBikes` ocurren de madrugada (cargas de batería, estados de anclaje, mantenimiento). Conviene filtrarlo siempre antes de modelar demanda.

**5/6**
Justo para resolver el reto de 2027 monté un sistema completo de redistribución predictiva:
- Predicción a 30 min con LightGBM + meteo + calendario local (MAE 0,78 bicis, R² 0,884).
- Filtro de intervenciones actuales de la furgoneta.
- Rutas multiparada reales con OSRM priorizando demanda y criticidad.

**6/6**
Evaluado sobre 187 días reales con la misma flota y una sola furgoneta:
- −12,8% de tiempo con estaciones inutilizadas frente a la operación actual (+707 horas recuperadas en 6 meses).
- Ibaiondo mejora un 42%, San Martín un 31% y Mendizorroza un 23%.

Código y análisis abiertos aquí:
https://github.com/eortas/gasteiz_bike_data

---

## Sugerencia de elementos visuales para acompañar la publicación

1. **Captura del dashboard en vivo** mostrando el mapa de estaciones, alertas a 30 minutos vista y la ruta multiparada recomendada.
2. **Gráfico comparativo de barras por estación** (% tiempo inactiva real vs. % tiempo inactiva con redistribución predictiva), destacando Ibaiondo (−42,3%), San Martín (−31,4%) y Mendizorroza (−23,3%).
3. **Tabla resumen de 3 cifras**: 94,8% disponibilidad de flota vs. 85,1% disponibilidad en estación vs. +707 horas recuperadas sin añadir bicis.
