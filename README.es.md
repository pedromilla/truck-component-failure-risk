# FleetHealth — qué camiones revisar antes de que falle un componente del motor

[![CI](https://github.com/pedromilla/truck-component-failure-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/pedromilla/truck-component-failure-risk/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-0E5A5C)
![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-A4521B)

*[English version](README.md)*

> **Aviso.** Datos reales de Scania que sus autores anonimizaron y alteraron: no se sabe qué pieza
> es el componente, qué mide cada variable ni en qué unidades está el tiempo. Los resultados
> describen patrones, no causas físicas, y los costos son las unidades relativas del desafío
> IDA 2024.

![Demo animada: la app ordena los camiones por el ahorro esperado de revisarlos, recalcula el costo de la flota con otros precios y capacidad del taller, explica el riesgo de un camión y muestra la curva de supervivencia del componente.](reports/figures/demo.gif)

## Resumen

<!-- results:tldr:start -->
- **Dolor:** una falla del componente en ruta cuesta entre 200 y 500 unidades del desafío de Scania, contra 7 a 10 de una revisión innecesaria; revisar por edad no ayuda (Weibull de la flota: 57.836, más que no revisar: 56.100).
- **Modelo:** Cox de riesgos proporcionales sobre variables de sensores hasta el punto de corte, elegido en validación y probado una vez en 5.045 camiones nunca vistos: costo **36.867** (34,3 % menos que no revisar; baseline logística 44.453). El mejor resultado publicado en el mismo conjunto es 36.724. El componente se desgasta (Weibull β = 2,40).
- **Decisión:** revisar cuando el costo esperado de no hacerlo supera al de la revisión: el 49,5 % de la flota (2.498 de 5.045 camiones), 111 de 142 fallas detectadas; si el taller no da abasto, revisar a los de mayor riesgo hasta su capacidad (en la app, como % de la flota y revisiones al día).
<!-- results:tldr:end -->

## En palabras simples

<!-- results:plain:start -->
**El problema.** Si el componente falla en ruta, el camión se detiene y hay que
reprogramar el transporte: según el desafío de Scania, eso cuesta entre 200 y 500 unidades,
contra 7 a 10 de una revisión que resulta innecesaria. El mantenimiento por calendario cambia
piezas sanas o llega tarde.

**Lo habitual** es revisar por edad o por kilometraje, o no revisar hasta que algo falla.

**Lo que hace FleetHealth.** Con las lecturas de los sensores de cada camión estima la
probabilidad de que el componente falle en las próximas 6, 12, 24 o 48 unidades de tiempo, y
recomienda revisar cuando el costo esperado de no hacerlo supera al de la revisión.

**Resultado en camiones que el modelo nunca vio** (5.045 camiones): el costo total baja de 56.100 (no revisar nunca) a **36.867**
(34,3 % menos). Se revisan 2.498
camiones y se detectan 111 de 142 fallas. Revisar
solo por edad (Weibull de la flota) cuesta 57.836, más que no
revisar. El mejor resultado publicado en el mismo conjunto, con la misma tabla de costos, es
36.724 (CatBoost; el modelo que esos autores eligieron en validación obtuvo
37.733): este modelo queda a 0,4 % del mejor.
<!-- results:plain:end -->

## Demo en vivo

- **App (Streamlit Community Cloud):** https://fleethealth.streamlit.app/
- **Respaldo estático (reporte Quarto en GitHub Pages):**
  https://pedromilla.github.io/truck-component-failure-risk/

Ambos leen resultados precalculados de `data/app/` y nunca entrenan. Pasos de despliegue:
[`docs/deploy.md`](docs/deploy.md).

### Cómo usar la demo (5 minutos, sin ser experto)

1. Lee la **«Guía rápida»**: el problema, por qué conviene y las palabras clave.
2. **1. Qué camiones revisar:** el ranking por ahorro esperado y un mapa de calor de cuándo
   fallaría el componente de cada camión.
3. **2. Costos y capacidad del taller:** pon tus costos y qué parte de la flota puede revisar tu
   taller; la curva de costo de la flota y el óptimo se recalculan, y «Llevarlo a tu taller» lo
   convierte en revisiones al día para una flota concreta.
4. **3. Por qué este camión:** qué características suben o bajan su riesgo.
5. **4–5. Vida del componente y resultados:** curvas de Kaplan-Meier y Weibull, y la comparación
   con los baselines y con resultados publicados.

Cada sección empieza con su conclusión en una frase. Junto a cada gráfico, «Cómo leerlo» lo
resume en tres puntos y «Más detalle» lo explica completo.

## Datos y licencia

| Fuente | Licencia | Uso |
|---|---|---|
| SCANIA Component X Dataset, v3 (Scania CV AB y Stockholm University; SND, DOI [10.5878/bnh5-ka77](https://doi.org/10.5878/bnh5-ka77)) | CC BY 4.0 | Lecturas, especificaciones, reparaciones, etiquetas |
| IDA 2024 Industrial Challenge (T. Lindgren) | CC BY 4.0 | Clases por ventana y matriz de costos |

23.550 camiones de entrenamiento (2.272 reparaciones del componente X), 5.046 de validación y
5.045 de prueba; 14 variables anonimizadas (8 contadores, 6 histogramas) y 8 especificaciones
categóricas. Cada archivo se verifica contra su SHA-256 publicado. Fuentes, checksums, clases,
costos y diccionario: [`data/README.md`](data/README.md). Artículo del dataset: Kharazian et al.,
*Scientific Data* 12:493 (2025).

## Enfoque

```mermaid
flowchart LR
  A[Lecturas, especificaciones<br/>y reparaciones] --> B[Variables al punto de corte<br/>solo lecturas pasadas]
  B --> C[Supervivencia: Kaplan-Meier,<br/>Weibull, Cox]
  B --> D[LightGBM, XGBoost AFT,<br/>Random Survival Forest]
  C --> E[GroupKFold por camión,<br/>calibración en validación]
  D --> E
  E --> F[Probabilidades por ventana:<br/>6, 12, 24, 48 unidades]
  F --> G[Menor costo esperado<br/>y capacidad del taller]
  G --> H[Prueba, evaluada una vez]
```

1. **Variables** (`features.py`): nivel, ritmo, pendientes y aceleración de los contadores;
   momentos y condiciones recientes de los histogramas; edad y especificaciones; solo con
   lecturas hasta el corte.
2. **Supervivencia** (`survival.py`): Kaplan-Meier por especificación con pruebas log-rank;
   Weibull de la flota; Cox sobre cortes ponderados.
3. **Modelos** (`models.py`): configuración fija, GroupKFold de 5 particiones por camión (C de
   Uno, Integrated Brier Score, AUC dependiente del tiempo, costo del desafío), calibración en
   validación (sus cortes se concentran cerca de la falla), SHAP y aportes exactos del Cox.
4. **Decisión** (`decision.py`): revisar cuando el costo esperado de no hacerlo supera al de la
   revisión, con el límite de capacidad del taller. Cada camión de prueba se observa una vez, en
   un momento distinto, así que la capacidad es una parte de la flota (revisada cuando los
   camiones pasan por mantención), no camiones por día.

## Resultados contra el baseline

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

Reportes completos: [`reports/models.md`](reports/models.md),
[`reports/decision.md`](reports/decision.md), [`reports/survival.md`](reports/survival.md) y la
[model card](reports/model_card.es.md).

**Comparación honesta con la literatura.** Las cifras publicadas son de Dimidov, Jafarnejad y
Frank (arXiv:2606.12486, 2026), que también citan las participaciones del desafío IDA 2024. Su
mejor costo en prueba (CatBoost, 36.724) es de un modelo que no eligieron en validación; el que
sí eligieron (XGBoost) obtiene 37.733. El Cox de este proyecto, elegido y calibrado en validación
y evaluado una vez en prueba, queda en ese mismo nivel. Los protocolos difieren (variables,
calibración, elección del modelo), así que es una verificación de cordura, no un ranking. Un
hallazgo va contra lo esperado: aquí los modelos de árboles no superaron a un modelo de
supervivencia lineal; `reports/models.md` explica qué se revisó y qué no.

## Cómo reproducir

```bash
make setup     # Python 3.11/3.12
make data      # descarga el dataset (~1,6 GB, con checksums) y arma las tablas Parquet
make features  # variables en los puntos de corte
make train     # supervivencia y baselines
make evaluate  # modelos (~30 min en 4 núcleos), decisión, tablas de la app, documentos
make figures   # gráficos PNG para el README (necesita Chrome o Chromium)
make app       # app Streamlit sobre data/app/
make test lint
```

`make all` corre data, features, train y evaluate. Semillas fijas (42).

## Cómo lo haría con señales reales

Las variables están anonimizadas, así que el proyecto describe patrones (un contador que crece
más rápido que lo normal, un histograma que se corre a sus bins superiores) y nunca afirma una
causa física. Con datos propios de una flota:

- **Señales con nombre:** temperatura y presión de aceite, horas a plena carga, códigos de falla;
  revisar cada patrón con ingenieros y descartar los que no tienen sentido físico.
- **Costos propios:** el precio real de una revisión, una grúa, un día de camión detenido y una
  entrega atrasada, en vez de la tabla del desafío; la app ya recalcula la decisión con otros
  costos.
- **Seguimiento:** recalcular el riesgo con cada lectura, medir cada mes si las alertas
  anticiparon las fallas reales y reentrenar cuando cambie la flota o su tipo de uso.

## Limitaciones, sesgos y ética

- **Datos alterados:** los dueños de los datos escalaron valores y modificaron frecuencias; las
  tasas absolutas y las unidades de tiempo no son interpretables.
- **Una sola foto:** cada camión de prueba se evalúa en una lectura (al azar); una flota en
  servicio se evaluaría muchas veces.
- **Cortes distintos:** validación y prueba toman los camiones más cerca de la falla que un corte
  uniforme; calibrar en validación supone que una flota real se parece a ellos.
- **Discriminación modesta:** el AUC para una falla próxima ronda 0,70; el valor viene de los
  costos asimétricos, así que la mayoría de las revisiones encuentra un componente sano (como
  pretende la matriz de costos).
- **Sin personas involucradas:** los camiones son anónimos; las decisiones afectan el
  mantenimiento, no a los conductores.

## Próximos pasos

- Evaluar cada lectura de un camión (riesgo en el tiempo) y alertar por cambios, no solo por
  niveles.
- Entrenar con el costo del desafío como pérdida e intervalos conformales.
- Una calculadora de la regla de decisión en stlite.

Código bajo [licencia MIT](LICENSE) © Pedro Milla. Los datos conservan su licencia
original.
