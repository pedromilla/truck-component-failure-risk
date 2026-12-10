# Model card — FleetHealth

*[English version](model_card.md)*

Riesgo de falla de un componente anonimizado del motor (componente X) en camiones Scania, a
partir de las lecturas de sensores hasta el presente, y una decisión de inspección que minimiza
el costo del desafío IDA 2024. Modelo elegido: Cox de riesgos proporcionales sobre puntos de
corte ponderados, con probabilidades por ventana calibradas en validación.

## Uso previsto

- **Usuario:** jefe de mantenimiento de flota.
- **Decisión que apoya:** qué camiones revisar en esta ronda, según el costo de una revisión, el de
  una falla en ruta y la capacidad del taller.
- **Fuera de alcance:** diagnosticar una causa física (las variables están anonimizadas),
  certificaciones de seguridad, disputas de garantía, cualquier decisión sobre conductores.

## Datos

SCANIA Component X Dataset v3 (SND, CC BY 4.0): 23.550 camiones de entrenamiento, 5.046 de
validación y 5.045 de prueba; anonimizados y alterados por sus dueños. Detalle:
[`data/README.md`](../data/README.md).

## Evaluación

- **Entrenamiento:** variables en puntos de corte, solo con lecturas hasta el corte; todas las
  lecturas de los camiones reparados y hasta diez de cada camión sin reparación, ponderadas para
  que cada camión pese uno.
- **Elección del modelo:** configuración fija; GroupKFold de 5 particiones por camión; el modelo
  con menor costo calibrado en validación (el Cox).
- **Calibración:** desplazamiento de priors en validación (un sesgo por clase), porque validación y
  prueba toman los camiones más cerca de la falla que los cortes de entrenamiento.
- **Prueba:** evaluada una vez con la configuración elegida.

<!-- results:tables:start -->
### Prueba: 5.045 camiones nunca vistos

Costo del desafío IDA 2024 (menor es mejor); cada camión recibe la decisión de menor costo esperado con probabilidades calibradas en validación; prueba evaluada una vez.

| Modelo | Costo en prueba | Inspecciones | AUC falla próxima | C de Uno (CV) |
|---|--:|--:|--:|--:|
| Cox de riesgos proporcionales (elegido en validación) | **36.867** | 2.498 | 0,698 | 0,641 |
| Random Survival Forest | 40.955 | 2.421 | 0,660 | 0,489 |
| Baseline: logística sobre la última lectura | 44.453 | 1.585 | 0,633 | 0,499 |
| XGBoost survival:aft | 49.726 | 1.127 | 0,580 | 0,524 |
| LightGBM multiclase | 51.344 | 964 | 0,581 | 0,503 |
| Baseline: Weibull de flota (solo edad) | 57.836 | 2.416 | 0,434 | 0,265 |
| Nunca inspeccionar | 56.100 | 0 | — | — |

Resultados publicados en el mismo conjunto de prueba y con la misma tabla de costos ([Dimidov et al., 2026](https://arxiv.org/abs/2606.12486); no recalculados aquí, protocolos no idénticos):

- Dimidov et al. 2026, CatBoost (el mejor en prueba): 36.724.
- Dimidov et al. 2026, XGBoost (elegido en validación): 37.733.
- Zhong y Wang 2024, Bi-LSTM: 39.123.
- Parton et al. 2024, red de grafos: 47.612.
- Carpentier et al. 2024, XGBoost: 49.671.
<!-- results:tables:end -->

La C de Uno es el valor de la validación cruzada de 5 particiones sobre un corte reservado por
camión (truncado en 48 unidades). Generado por `make evaluate`
([`src/fleethealth/docs.py`](../src/fleethealth/docs.py)).

## Limitaciones

- Datos alterados y anonimizados: patrones, no causas; las unidades de tiempo no son reales.
- Un corte al azar por camión de prueba; en servicio el riesgo se recalcularía con cada lectura.
- La calibración supone que una flota real se parece a los cortes de validación.
- La discriminación es modesta (AUC cercano a 0,70 para una falla en 48 unidades); el ahorro viene
  de los costos asimétricos, así que la mayoría de las revisiones encuentra un componente sano.
- Los modelos de árboles rindieron menos en este planteamiento; `reports/models.md` explica qué se
  revisó.

## Sesgos y equidad

No se evalúa a personas. Las especificaciones (tipos de camión) cambian el riesgo; una flota con
una mezcla inusual de tipos necesitaría recalibrar.

## Consideraciones éticas

Un «no revisar» equivocado puede terminar en una falla en ruta; la regla de decisión lo pondera con
los costos del desafío y un jefe de mantenimiento puede subirlos en la app. El modelo apoya, no
reemplaza, el criterio del taller.

## Reproducibilidad

`make setup && make all` con Python 3.11 o 3.12, dependencias fijadas y semillas fijas.
