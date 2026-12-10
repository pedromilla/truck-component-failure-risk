# Despliegue, figuras y GIF de la demo

La app nunca entrena: lee `data/app/` (menos de 1 MB, escrito por `make evaluate`). La interfaz
está en español.

## 1. Streamlit Community Cloud (app en vivo)

1. Entra a <https://share.streamlit.io> con la cuenta de GitHub dueña del repositorio.
2. **Create app** → **Deploy a public app from GitHub**:
   - Repository: `[GITHUB_USER]/truck-component-failure-risk`, branch `main`.
   - Main file path: `app/streamlit_app.py`.
   - App URL: un subdominio corto, por ejemplo `fleethealth`.
   - **Advanced settings** → Python **3.12**. No se necesitan secretos.
3. **Deploy.** La instalación usa `requirements.txt` (sin las librerías del pipeline).
4. Revisa que se vean el aviso y las seis secciones, y copia la URL en `DEMO_URL_P02` del
   `profile.yaml` del espacio de trabajo.

## 2. GitHub Pages (respaldo estático con Quarto)

1. **Settings** → **Pages** → Source: **GitHub Actions**. Con `gh`:
   `gh api -X POST repos/[GITHUB_USER]/truck-component-failure-risk/pages -f build_type=workflow`.
2. **Actions** → **Pages (static Quarto report)** → **Run workflow** (también corre en cada push
   a `main` que cambie `data/app/`, el paquete o el script del reporte).
3. Abre `https://[GITHUB_USER].github.io/truck-component-failure-risk/`.

En local: `python scripts/build_report.py`, luego `quarto render report` y sirve
`report/_site` con `python -m http.server -d report/_site`.

## 3. Figuras

`make figures` exporta cuatro gráficos de la app a `reports/figures/*.png` con el mismo código de
la app. Necesita kaleido (incluido en `make setup`) y Chrome o Chromium. Para copiarlas al sitio:

```bash
.venv/Scripts/python -m fleethealth.figures --copy-to ../portfolio-site/proyectos/img/fleethealth
```

## 4. GIF de la demo (`reports/figures/demo.gif`)

Graba unos 20 segundos de la app local (`make app`) a 1280 x 720 con ScreenToGif:

1. El aviso y la guía rápida (2 s).
2. **1. Qué camiones revisar:** el ranking y el mapa de calor.
3. **2. Costos y capacidad:** sube el costo de una falla y baja la capacidad del taller.
4. **3. Por qué este camión:** elige otro camión.
5. **4. Vida del componente:** cambia a la especificación 7.

Exporta a 10–12 cuadros por segundo y 960 px de ancho, bajo 5 MB.
