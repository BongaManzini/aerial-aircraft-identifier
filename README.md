# ️ AeroScan AI: Deep Learning Aerial Image Aircraft Identifier

> **UniSA Annual Hackathon Challenge Project** 
> **Challenge:** "Given these images, use AI and ML techniques to identify aircraft." 
> **Deliverable:** A platform where the user drops an image of an aircraft and it is correctly detected, classified, and analyzed. 
> **Author:** Bonga Manzini (UNISA BSc Informatics Student)

---

## The Story Behind This Project

At the **UniSA Annual Hackathon**, we were given aerial and satellite imagery of airfields and tasked with building a computer vision model that can detect and classify aircraft.

Identifying aircraft from the sky is completely different from ordinary photos:
1. **No Fixed Up/Down Orientation:** An aircraft on an apron or taxiway can face any rotation angle from $0^\circ$ to $360^\circ$.
2. **Harsh Tarmac Glare & Shadows:** Sun shadows can sometimes be larger than the plane itself, and white runway stripes can fool standard edge detectors.
3. **Scale Variance:** A light Cessna 172 is tiny compared to a four-engine C-130 Hercules transport or a Boeing 777.

I built **AeroScan AI** as an interactive platform where you can drag and drop an aerial photo (or choose from preset flightline samples) and immediately see the detected bounding box, classified aircraft category, and aerodynamic telemetry.

---

## DOTA Dataset Master Taxonomy & Detection Categories

AeroScan AI implements dual-task Automated Target Recognition (ATR) based on the **DOTA (Dataset for Object Detection in Aerial Images)** benchmark standard:

### 1. DOTA Category: `airport` (Macroscopic Airfield Complexes)
- **International Airport Hubs:** Multi-runway commercial airfields with satellite terminal aprons and jet bridges (e.g., O.R. Tambo International / FAOR).
- **Tactical Military Airbases:** Hardened airfields with alert taxiways, revetments, and blast shelters (e.g., Waterkloof AFB / FAWK).
- **Active Runway Complexes:** Dual high-speed asphalt/concrete runways with threshold markings and touchdown zones.
- **Regional Civilian Airstrips:** General aviation flight training airfields with maintenance hangars and aprons.

### 2. DOTA Category: `plane` & `helicopter` (All Aircraft Types)
- **Military Fighter Jets:** Delta / cropped swept wings with internal fuselage turbofans (e.g., JAS 39 Gripen, F-16 Falcon, F-22).
- **Commercial Jetliners (Narrow-Body):** Low swept wings with dual under-wing turbofans (e.g., Boeing 737-800, Airbus A320).
- **Commercial Jetliners (Wide-Body Heavy):** Intercontinental heavy transports with raked wingtips (e.g., Boeing 777-300ER, Airbus A350).
- **Heavy Tactical Airlifters:** High straight wings with quad turboprops (e.g., Lockheed C-130 Hercules).
- **Strategic Heavy Transports:** Swept high wings with T-tail and quad turbofans (e.g., Boeing C-17 Globemaster III).
- **Combat Attack Helicopters:** Main rotor discs, stub weapon wings, and tail booms (e.g., Denel Rooivalk, Apache AH-64).
- **Executive Business Jets:** High sweep wings with aft fuselage mounted engines (e.g., Gulfstream G650).
- **General Aviation Propellers:** High fixed straight wings with nose piston engines (e.g., Cessna 172 Skyhawk).
- **Tactical Recon UAVs:** High aspect-ratio glider wings with twin booms (e.g., Bayraktar TB2, MQ-9 Reaper).

---

## How It Works (Multi-Scale Technical Pipeline)

1. **Multi-Scale Feature Pyramid Network (FPN):** Bridges the **100x scale gap** between multi-kilometer airport complexes ($1,000\text{m} - 4,500\text{m}$) at stride 32/64 and compact airframes ($8\text{m} - 74\text{m}$) at stride 4/8.
2. **Oriented Bounding Boxes (OBB):** Regresses $(x, y, w, h, \theta)$ to eliminate up to $198\%$ bounding box area inflation caused by arbitrary aircraft headings and angled runways.
3. **Contrast Limited Adaptive Histogram Equalization (CLAHE):** Suppresses specular tarmac glare and normalizes white/yellow painted taxiway markings.
4. **Interactive Browser Platform:** Sub-40ms real-time dual-target detection without requiring a server GPU.

---

## Running the Project Locally

### 1. Interactive Web Platform
Open `index.html` in your web browser, or serve it with Python:
```bash
python3 -m http.server 8080
# Open http://localhost:8080 in your browser
```

### 2. Python CLI Inference Pipeline
```bash
python3 aircraft_classifier.py sample_gripen_fighter.jpg
```

### 3. Exploratory Data Analysis (EDA) & Computer Vision Notebook
Explore the complete analytical notebook with 7 multi-panel figures covering airframe morphometrics, polar heading rose distributions, sun-shadow optics, PCA latent spaces, CLAHE processing, and confusion matrices:
```bash
# Open with Jupyter Notebook or VS Code
jupyter notebook aerial_aircraft_eda_and_modeling.ipynb
```


---

## Contributing & Pull Requests

Fellow students and computer vision enthusiasts are welcome to contribute!
- Adding more aircraft classes (e.g., business jets, seaplanes, supersonic transports).
- Improving YOLO or ONNX model weights.
- Enhancing satellite imagery tile scrapers.

Feel free to fork, make your changes, and open a Pull Request!
