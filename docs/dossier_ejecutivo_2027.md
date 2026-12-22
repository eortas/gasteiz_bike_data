# Dossier Ejecutivo: Optimización Predictiva de la Redistribución de MugiBIKE para 2027

**Propuesta técnica para el Área de Movilidad (Ayuntamiento de Vitoria-Gasteiz) y la operadora del servicio**
**Fecha:** 22 de diciembre de 2026
**Referencia:** Balance del primer año de MugiBIKE (nota de prensa municipal de 22/12/2026) y datos públicos en tiempo real de la red (19/06/2026 – 22/12/2026, 187 días, 53.280 lecturas).

---

## 1. Punto de partida: el diagnóstico del primer año y el reto de 2027

El balance oficial del primer año confirma la consolidación de MugiBIKE en Vitoria-Gasteiz: más de **51.700 desplazamientos**, un crecimiento del **161%** entre enero y noviembre, más de **6.400 personas usuarias** y una **disponibilidad media de flota superior al 91%**.

Para 2027, el Ayuntamiento ha definido una prioridad clara:

> Consolidar el servicio con la red y los recursos actuales, prestando especial atención a la **distribución de las bicicletas entre las estaciones** y a la **mejora de su disponibilidad**.

El análisis independiente de 187 días de lecturas cada 5 minutos de las 12 estaciones de corta duración **confirma exactamente ese diagnóstico** y explica dónde está el margen de mejora:

- **No falta flota global**: la disponibilidad a las 04:00 AM sobre las 50 bicicletas licitadas alcanza el **91,4%** en el histórico completo (**94,8%** si se excluyen los cierres programados de La Blanca y el corte de finales de octubre), con picos de hasta **79 bicicletas** simultáneas en estaciones en verano.
- **El cuello de botella es el desequilibrio entre estaciones**: en horario operativo (06:00–23:00), una estación promedio permanece **sin bicicletas el 14,3% del tiempo** (14,9% hasta el 30 de noviembre). Mientras estaciones céntricas como Obispo Ballester (6,4%) o Estación de Autobuses (6,8%) rara vez se vacían, las estaciones periféricas y universitarias sufren vaciados frecuentes: **Mendizorroza (28,3%)**, **Universidad (19,3%)**, **Zabalgana (16,2%)** y **AUO-HUA (15,5%)**.
- **Corredores pendulares marcados**: en días laborables, estaciones como **Ibaiondo** (uno de los extremos del itinerario más utilizado junto a **Plaza de Leizaola**) se vacían de forma sistemática entre las 06:00 y las 09:59 y reciben bicis entre las 12:00 y las 15:59.

---

## 2. Solución ya desarrollada y operativa: BiciVitoria / MugiBIKE Ops

Se ha desarrollado un sistema completo de inteligencia logística, actualmente desplegado y operativo en tiempo real sobre la API pública de MugiBIKE, que actúa **sin requerir nuevas bicicletas, nuevas estaciones ni vehículos adicionales**:

1. **Predicción de vaciados a 30 minutos vista (Machine Learning — LightGBM)**
   - Combina el estado actual de cada estación, tendencias recientes (15 y 30 minutos), meteorología en tiempo real (Open-Meteo: temperatura, viento, lluvia) y calendario local de Vitoria-Gasteiz (festivos, La Blanca, San Prudencio, calendario académico UPV/EHU).
   - **Precisión medida en validación temporal estricta**: error medio absoluto (**MAE**) de **0,78 bicicletas** (0,83 en validación cruzada temporal), **R² de 0,884** y **76,2% de sensibilidad (recall)** en la detección anticipada de vaciados.

2. **Separación de demanda real frente a la furgoneta actual**
   - Un módulo específico identifica los traslados atribuibles al operario actual (~33 bicicletas/día de alta confianza, un 6,0% de la actividad observada) para modelar la **demanda real de clientes por estación, hora y tipo de día** sin distorsiones.

3. **Motor de rutas multiparada para la furgoneta (VRP sobre red viaria real OSRM)**
   - Prioriza intervenciones combinando criticidad de vaciado, demanda esperada en esa franja, déficit previsto y tiempo real de conducción en Vitoria-Gasteiz.
   - Ajusta dinámicamente cuántas bicicletas reponer según la salida neta esperada de cada estación y protege las estaciones origen con una reserva mínima de seguridad.

4. **Panel de control en vivo y pipeline automatizado**
   - Dashboard interactivo en tiempo real con alertas y rutas recomendadas, respaldado por reentrenamiento automático diario y control de calidad antes de cada actualización.

---

## 3. Impacto medido sobre 187 días de operación real

El motor se ha evaluado mediante simulación histórica completa (187 días, horario operativo 06:00–23:00) comparando el escenario sin redistribución, la operación real observada y la redistribución guiada por demanda y predicción con **una única furgoneta** (56,0% de ocupación de jornada):

| Escenario | Tiempo de estaciones inactivas (06:00–23:00) | Horas inactivas (6 meses) | Mejora vs. sin furgoneta | Mejora vs. operación real |
|---|---:|---:|---:|---:|
| Sin furgoneta (contrafactual) | 15,56% | 5.874,4 h | — | — |
| Operación real observada | 14,66% | 5.534,9 h | 5,8% | — |
| **Redistribución predictiva por demanda** | **12,79%** | **4.827,2 h** | **17,8%** | **12,8%** |

**Resultado global**: se recuperan **707,7 horas de estación operativa** en 6 meses (**−12,8%** de indisponibilidad respecto a la operación real actual), manteniendo los mismos recursos físicos.

### Impacto destacado por estación (vs. operación real observada)

| Estación | Inactiva real | Inactiva con sistema | Mejora vs. real | Horas recuperadas |
|---|---:|---:|---:|---:|
| **C.C. Ibaiondo** | 13,72% | **7,92%** | **−42,3%** | +182,3 h |
| **Ayuntamiento San Martín** | 12,51% | **8,58%** | **−31,4%** | +123,5 h |
| **Mendizorroza** | 28,53% | **21,90%** | **−23,3%** | +208,7 h |
| **Sancho el Sabio** | 14,24% | **11,34%** | **−20,3%** | +91,1 h |
| **AUO – HUA** | 15,83% | **13,29%** | **−16,0%** | +79,8 h |
| **C.C. Zabalgana** | 17,03% | **14,68%** | **−13,8%** | +73,8 h |
| **C.C. Salburua** | 15,40% | **13,49%** | **−12,4%** | +60,1 h |
| **Universidad** | 19,67% | **18,32%** | **−6,9%** | +42,5 h |

*Nota de transparencia técnica*: las tres estaciones con mayor stock habitual que actúan como donantes (Obispo Ballester, Estación de Autobuses y Plaza de Leizaola) ceden un margen controlado de disponibilidad (pasan de 6,4%–10,2% a 7,9%–11,1%), manteniéndose todas por debajo del 11,1% mientras el conjunto de la red gana más de 700 horas operativas. Ajustar la reserva mínima en Obispo Ballester es una mejora inmediata ya identificada.

---

## 4. Propuesta de piloto para el primer trimestre de 2027

El sistema ya funciona de extremo a extremo con datos públicos. Para llevarlo a operación real junto a Movilidad y la operadora, se propone un **piloto de 4 a 6 semanas sin coste de infraestructura**:

1. **Integración de telemetría interna (opcional pero de alto valor)**: incorporar registros reales de viajes (origen-destino) y estado de batería/avería de anclajes para eliminar el ruido de estado de la API pública y afinar aún más la predicción.
2. **Validación en campo (modo copiloto)**: durante 2 semanas, la furgoneta consulta las rutas sugeridas por el panel en tiempo real junto a su operativa habitual para calibrar tiempos de carga/descarga y restricciones de tráfico.
3. **Evaluación A/B en producción**: medir durante 4 semanas la reducción de horas vacías en las estaciones críticas (Mendizorroza, Universidad, Ibaiondo, Zabalgana y Salburua) y el impacto directo en viajes completados.

---

## 5. Contacto y demostración en vivo

El código, los análisis reproducibles, el simulador A/B y el panel en tiempo real están disponibles para una sesión de demostración técnica de 30 minutos con el equipo de Movilidad y la operadora.

- **Repositorio del proyecto:** https://github.com/eortas/gasteiz_bike_data
- **Dashboard en vivo:** disponible bajo demostración directa en Streamlit / Render
