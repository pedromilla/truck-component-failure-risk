"""Plain-language texts of the app (Spanish), for managers, general users and recruiters.

Every figure comes from metrics.json (precomputed reports); the texts hold none of their own.
"""

from __future__ import annotations

from fleethealth.fmt import num, pct

DISCLAIMER = (
    "**Aviso.** Demostración con datos reales de Scania (SCANIA Component X, licencia CC BY 4.0) "
    "que sus autores **anonimizaron y alteraron**: no se sabe qué pieza es el «componente X», "
    "qué mide cada variable ni en qué unidades está el tiempo. Los gráficos muestran **patrones, "
    "no causas físicas**, y los costos son las unidades relativas del desafío IDA 2024."
)

INTRO = (
    "Ayuda a un jefe de mantenimiento de flota a decidir **a qué camiones revisarles un "
    "componente del motor cuando pasan por mantención**, para que no falle en ruta, gastando lo "
    "menos posible entre revisiones innecesarias y fallas sin aviso. No hace falta saber "
    "estadística para usarla."
)


def len_fleet(m: dict) -> int:
    return int(m["decision"]["test_vehicles"])


def why(m: dict) -> str:
    """The problem, the usual method and the honest result, from the reports."""
    t, ref, dec = m["test"], m["reference_test"], m["decision"]["rules"]["test"]["bayes"]
    cox = t["cox"]["challenge_cost"]
    never = ref["always_0"]
    best_lit = min(d["test_cost"] for d in m["literature"])
    chosen_lit = m["literature"][1]["test_cost"]
    return f"""**El problema.** Si el componente falla en ruta, el camión se detiene y hay que
reprogramar el transporte: según el desafío de Scania, eso cuesta entre 200 y 500 unidades,
contra 7 a 10 de una revisión que resulta innecesaria. El mantenimiento por calendario cambia
piezas sanas o llega tarde.

**Lo habitual** es revisar por edad o por kilometraje, o no revisar hasta que algo falla.

**Lo que hace FleetHealth.** Con las lecturas de los sensores de cada camión estima la
probabilidad de que el componente falle en las próximas 6, 12, 24 o 48 unidades de tiempo, y
recomienda revisar cuando el costo esperado de no hacerlo supera al de la revisión.

**Resultado en camiones que el modelo nunca vio** ({num(len_fleet(m))} camiones): el costo total baja de {num(never)} (no revisar nunca) a **{num(cox)}**
({pct((never - cox) / never, signed=False)} menos). Se revisan {num(dec["inspections"])}
camiones y se detectan {num(dec["failures_caught"])} de {num(dec["failures"])} fallas. Revisar
solo por edad (Weibull de la flota) cuesta {num(t["weibull"]["challenge_cost"])}, más que no
revisar. El mejor resultado publicado en el mismo conjunto, con la misma tabla de costos, es
{num(best_lit)} (CatBoost; el modelo que esos autores eligieron en validación obtuvo
{num(chosen_lit)}): este modelo queda a {pct(abs(cox - best_lit) / best_lit)} del mejor."""


HOW_TO = """**Cómo usarla, en 4 pasos** (unos 5 minutos):

1. **Qué camiones revisar.** Mira el ranking: arriba están los camiones donde una revisión ahorra
   más. El mapa de calor dice cuándo fallaría el componente.
2. **Costos y capacidad del taller.** Mueve los deslizadores con tus costos y qué parte de la
   flota puede revisar tu taller: el gráfico muestra cuánto cuesta la flota y cuántas fallas se
   evitan. En «Llevarlo a tu taller» lo pasas a revisiones por día.
3. **Por qué este camión.** Elige un camión para ver qué lo pone en riesgo.
4. **Vida del componente y resultados.** Cómo se desgasta el componente en la flota y cómo se
   compara este método con otros.

Cada sección abre con su conclusión; al lado del gráfico están los controles, **«Cómo
leerlo»** y, con un clic, **«Más detalle»**. En los gráficos: pasa el mouse para ver valores,
arrastra para acercar y haz doble clic para volver."""

GLOSSARY = """- **Componente X:** una pieza del motor cuyo nombre Scania mantiene en reserva.
- **Unidad de tiempo (u.):** tiempo de operación del camión, en unidades anonimizadas.
- **Ventana de falla:** cuánto falta para que falle: menos de 6 u., 6 a 12, 12 a 24, 24 a 48 o
  más de 48 (o nunca).
- **Probabilidad:** estimación del modelo de que el componente falle dentro de esa ventana.
- **Ahorro esperado:** cuánto se evita, en promedio, revisando ese camión en vez de no hacerlo.
- **Costo del desafío:** la tabla de costos que definieron los expertos de Scania: 7 a 10 por
  revisar un camión sano, 200 a 500 por una falla sin aviso o avisada tarde.
- **Kaplan-Meier y Weibull:** curvas que muestran qué parte de la flota sigue sin falla a cada
  edad."""

RANKING = """**Qué muestra.** Los camiones ordenados por **ahorro esperado** de revisarlos ahora (con
los costos del desafío). El mapa de calor muestra, para los primeros, la probabilidad de que el
componente falle en cada ventana: más oscuro, más probable.

**Cómo leerlo.** Las probabilidades parecen bajas (5 a 20 %), pero una falla cuesta tanto que
revisar ya conviene. La **urgencia sugerida** es la ventana que conviene anticipar.

**Cómo usarlo.** Elige cuántos camiones mostrar. La lista completa se puede descargar en CSV.
La columna «qué pasó después» muestra lo que ocurrió de verdad: estos camiones son históricos y
el modelo no los vio al entrenar."""

COSTS = """**Qué muestra.** El costo total de la flota si, cuando cada camión pasa por mantención,
el taller revisa además el componente solo a los de mayor riesgo, hasta la parte de la flota que
puede absorber. La línea cobre es el costo real (con lo que pasó después); la punteada, el que
esperaba el modelo; la línea gris, no revisar ninguno. La estrella es el óptimo sin límite de
taller.

**Qué son los camiones de prueba.** Camiones distintos, observados cada uno una sola vez, en un
momento distinto de su vida: no es una fila para un mismo día. Por eso la capacidad se mide en
porcentaje de la flota y no en camiones por día.

**Por qué conviene revisar tantos.** En la tabla del desafío, revisar un camión sano cuesta 7 a
10 y una falla en ruta, 200 a 500: revisar es entre 20 y 70 veces más barato. Por eso conviene
revisar a cualquier camión con más de un 2 a 3,5 % de riesgo, aproximadamente, aunque al final
fallen pocos.

**Cómo leerlo.** La curva baja rápido al principio (los primeros camiones son los más
riesgosos) y se aplana: cada revisión adicional ahorra menos.

**Cómo usarlo.** Cambia el **costo de revisar un camión sano**, el **costo de una falla en ruta**
y la **capacidad del taller**. En **Llevarlo a tu taller** pon cuántos camiones tiene tu flota y
cada cuántos días pasa cada uno por mantención: la app lo convierte en revisiones al día."""


def workshop_text(trucks: int, days: int, share: float, optimum: float) -> str:
    """The inspected share of the fleet as extra checks a day, for a fleet of `trucks` that comes
    in for service every `days` days (example values the reader can change)."""
    per_day = trucks / days
    return (
        f"**En tu taller (ejemplo).** Con {num(trucks)} camiones que pasan por mantención cada "
        f"{num(days)} días llegan unos {num(per_day, decimals=1)} al día. Revisar además el "
        f"componente al {pct(share)} de mayor riesgo suma {num(per_day * share, decimals=1)} "
        f"revisiones al día; llegar al óptimo ({pct(optimum)}), "
        f"{num(per_day * optimum, decimals=1)}. Cambia la flota y los días en «Llevarlo a tu "
        "taller»."
    )


WATERFALL = """**Qué muestra.** Qué características de este camión suben (cobre) o bajan (petróleo) su riesgo
frente al camión promedio de la flota, según el modelo de Cox. Las barras se suman: el total
dice cuántas veces más riesgo tiene que el promedio.

**Cómo leerlo.** Las variables están anonimizadas: «contador 427: ritmo medio» significa que ese
contador del camión crece más rápido que el promedio, sin que sepamos qué mide. Es un patrón
estadístico, no un diagnóstico mecánico.

**Cómo usarlo.** Elige un camión del ranking en el selector."""

KM = """**Qué muestra.** Qué parte de los camiones sigue sin reparar el componente a cada edad
(curva de Kaplan-Meier, con su intervalo), y la curva Weibull ajustada a toda la flota.

**Cómo leerlo.** Si la curva cae cada vez más rápido, el componente se **desgasta** con el uso
(β mayor que 1). Al elegir una especificación, cada línea es un tipo de camión: las que caen
antes fallan más pronto. Donde la Weibull se separa de Kaplan-Meier (a edades altas, donde
quedan pocos camiones observados) la Weibull es una simplificación.

**Cómo usarlo.** Elige la flota completa o una especificación en el selector."""

RESULTS = """**Qué muestra.** El costo total en los 5.045 camiones de prueba de cada modelo de este
proyecto, de no revisar nunca y de los resultados publicados por otros autores en el mismo
conjunto con la misma tabla de costos (en gris claro; no recalculados aquí).

**Cómo leerlo.** Más corta es mejor. La prueba es honesta: los modelos se eligieron y calibraron
sin mirar estos camiones, y se evaluaron una sola vez."""

REAL_SIGNALS = """Con datos sin anonimizar, de una flota propia, cambiaría tres cosas:

- **Variables con nombre.** Con señales reales (temperatura y presión de aceite, horas a plena
  carga, códigos de falla) se puede revisar con ingenieros si un patrón tiene sentido físico y
  descartar los que no.
- **Costos propios.** Reemplazar la tabla del desafío por el costo real de una revisión, de una
  grúa, de un día de camión detenido y de una entrega atrasada.
- **Seguimiento continuo.** Recalcular el riesgo con cada lectura nueva y medir cada mes si las
  alertas anticiparon las fallas reales; reentrenar cuando cambie la flota."""


def results_text(m: dict) -> str:
    t, ref = m["test"], m["reference_test"]
    lines = [
        f"- Cox (este proyecto): **{num(t['cox']['challenge_cost'])}**; Random Survival Forest "
        f"{num(t['rsf']['challenge_cost'])}; baseline logística {num(t['logistic']['challenge_cost'])}; "
        f"no revisar nunca {num(ref['always_0'])}.",
        f"- Los modelos de árboles (LightGBM {num(t['lightgbm']['challenge_cost'])}, XGBoost "
        f"{num(t['xgboost_aft']['challenge_cost'])}) quedaron por detrás del Cox en prueba.",
        "- Resultados publicados (Dimidov et al., 2026): "
        + ", ".join(
            f"{d['label_es'].split(', ', 1)[1]} {num(d['test_cost'])}" for d in m["literature"][:2]
        )
        + ". Los protocolos no son idénticos: la comparación es orientativa.",
    ]
    return "\n".join(lines)


# Three short reading tips per section, shown next to the chart (the full texts above stay one
# click away, under «Más detalle»).
TIPS = {
    "ranking": [
        "Cada fila es un camión, ordenado por el ahorro de revisarlo ahora.",
        "Más oscuro, más probable que el componente falle en esa ventana.",
        "Aunque 5 a 20 % parezca poco, una falla en ruta cuesta tanto que revisar conviene.",
    ],
    "costs": [
        "Eje horizontal: qué parte de la flota se revisa, de mayor a menor riesgo.",
        "La línea cobre es el costo real; la punteada, el que esperaba el modelo.",
        "La línea vertical es tu capacidad; la estrella, el óptimo sin límite de taller.",
    ],
    "why": [
        "Cobre sube el riesgo y petróleo lo baja, frente al camión promedio.",
        "Las barras se suman: el total dice cuántas veces más riesgo tiene.",
        "Las variables están anonimizadas: son patrones, no un diagnóstico mecánico.",
    ],
    "life": [
        "Cada curva es la parte de los camiones que sigue sin reparar a cada edad.",
        "Si cae cada vez más rápido, el componente se desgasta con el uso.",
        "Por especificación, las líneas que caen antes fallan más pronto.",
    ],
    "results": [
        "Más corta es mejor: es el costo total en 5.045 camiones nunca vistos.",
        "Cobre es este proyecto; gris oscuro, no revisar nunca.",
        "Gris claro son resultados publicados por otros autores (no recalculados aquí).",
    ],
}
