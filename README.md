# Aerial Aircraft Identifier

**Discipline:** AI & Data Science

Aerial Aircraft Identifier (AeroScan AI) is a computer vision project built for the UniSA Annual Hackathon to detect and classify military and commercial aircraft in aerial and satellite imagery. It addresses top-down rotation variance, tarmac glare, sun shadows, and extreme scale differences between small airframes and multi-kilometer airfield complexes. The repository includes an interactive browser interface, a Python inference script, and an exploratory analysis notebook.

## What it does

- **DOTA-aligned detection (`airport`, `plane`, `helicopter`):** Classifies airfield infrastructure (international hubs like O.R. Tambo / FAOR, military airbases like Waterkloof AFB / FAWK, runway complexes, regional airstrips) alongside aircraft categories including fighter jets (JAS 39 Gripen, F-16, F-22), narrow- and wide-body airliners (Boeing 737-800, Airbus A320, Boeing 777-300ER, Airbus A350), tactical/strategic transports (C-130 Hercules, C-17 Globemaster III), attack helicopters (Denel Rooivalk, Apache AH-64), business jets (Gulfstream G650), general aviation props (Cessna 172), and UAVs (Bayraktar TB2, MQ-9 Reaper).
- **Oriented Bounding Boxes (OBB):** Regresses `(x, y, w, h, θ)` across 0°–360° headings, avoiding up to 198% bounding box area inflation from axis-aligned boxes on angled airframes and runways.
- **Multi-scale Feature Pyramid Network (FPN):** Bridges the ~100x scale gap between airport complexes (1,000 m–4,500 m at stride 32/64) and individual aircraft (8 m–74 m at stride 4/8).
- **CLAHE preprocessing:** Applies Contrast Limited Adaptive Histogram Equalization to reduce specular tarmac glare and normalize high-contrast runway and taxiway markings.
- **Browser and CLI workflows:** Supports drag-and-drop or preset sample inspection in `index.html` (sub-40 ms client-side detection without a server GPU), CLI inference via `aircraft_classifier.py`, and analysis across 7 multi-panel EDA figures in `aerial_aircraft_eda_and_modeling.ipynb` (airframe morphometrics, polar heading distributions, sun-shadow optics, PCA latent spaces, CLAHE comparisons, and confusion matrices).

## Stack

- **Notebook & Analysis:** Jupyter Notebook, Python (`requirements.txt`)
- **Web Interface:** HTML/JavaScript (`index.html`)
- **Benchmark Taxonomy:** DOTA (Dataset for Object Detection in Aerial Images)

## Running locally

Install Python dependencies:

```bash
pip install -r requirements.txt
```

**Web interface**

Open `index.html` in a browser or serve the directory over HTTP:

```bash
python3 -m http.server 8080
```

Then visit `http://localhost:8080`.

**CLI inference**

```bash
python3 aircraft_classifier.py <path-to-image>
```

**EDA and modeling notebook**

```bash
jupyter notebook aerial_aircraft_eda_and_modeling.ipynb
```
