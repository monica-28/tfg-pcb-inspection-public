# TFG PCB Inspection

Evaluacion de tecnicas de vision por computador para el control de calidad de PCBs en la Industria 4.0.

El repositorio separa los experimentos de LEDs y PCBs, los datos, los modelos YOLO, las notebooks y los resultados. Los scripts de `scripts/` son la forma recomendada de ejecutar las pipelines desde linea de comandos.

> **Nota de confidencialidad:** Se han omitido de la version publica las imagenes y datasets de PCBs, los Gerbers y la informacion relativa a productos de clientes. Tambien se han eliminado referencias personales y salidas de notebooks que pudieran contener datos sensibles. Los datos de LEDs se mantienen disponibles.

## Estructura

- `data/`: datos de entrada, datasets YOLO y referencias de PCB.
- `models/`: modelos entrenados.
- `notebooks/`: exploracion, entrenamiento y validacion.
- `results/`: salidas generadas por experimentos y validaciones.
- `scripts/`: comandos ejecutables para inspeccion, conversion y utilidades.
- `src/common/`: rutas, constantes y utilidades compartidas.
- `src/leds/`: analisis de polaridad de LEDs.
- `src/pcb/toma_1/`: preprocesado y validacion geometrica de PCB toma 1.
- `src/pcb/toma_2/`: preprocesado RGB/depth, correccion de altura y validacion de PCB toma 2.

## Instalacion

Con `venv`:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Con conda:

```bash
conda env create -f environment.yml
conda activate pcb-inspection-tfg
```

`pyrealsense2` es necesario para la toma 2 y para capturar datos con camara Intel RealSense. Los scripts de Gerber usan el ejecutable externo `gerbv`, que debe estar instalado y disponible en el `PATH`.

## Rutas por defecto

Las rutas principales estan centralizadas en `src/common/config.py`:

- Modelo de fiduciales toma 1: `models/pcb/toma_1/modfiducial.pt`
- Modelo de componentes toma 1: `models/pcb/toma_1/best.pt`
- Modelo de fiduciales toma 2: `models/pcb/toma_2/modfiducial.pt`
- Modelo de componentes toma 2: `models/pcb/toma_2/best.pt`
- Imagen base de homografia: `data/pcbs/base_image.png`
- Posiciones esperadas desde Gerber: `data/pcbs/expected_positions_from_gerber.csv`

Los puntos destino de homografia se esperan en orden `[TL, TR, BL, BR]`:

```python
DEFAULT_DST_POINTS = [
    (193, 99),
    (2397, 99),
    (189, 1833),
    (2419, 1833),
]
```

## PCB Toma 1

`scripts/run_pcb_inspection_take1.py` procesa imagenes RGB de PCB. Primero detecta fiduciales, aplica la homografia y, opcionalmente, valida la geometria de componentes contra las posiciones esperadas.

Procesar una imagen y guardar la salida:

```bash
python scripts/run_pcb_inspection_take1.py --input data/dataset_comp/raw1/IMG_20250609_152137.jpg --output-dir results/pcb/toma_1
```

Procesar todas las imagenes de una carpeta:

```bash
python scripts/run_pcb_inspection_take1.py --input data/dataset_comp/raw1 --output-dir results/pcb/toma_1
```

Procesar y ejecutar validacion geometrica:

```bash
python scripts/run_pcb_inspection_take1.py --input data/dataset_comp/raw1/IMG_20250609_152137.jpg --output-dir results/pcb/toma_1 --validate --validation-conf 0.25 --hide-validation-plots
```

Opciones utiles:

- `--model`: modelo YOLO para detectar fiduciales.
- `--conf`: confianza minima para fiduciales.
- `--show`: muestra pasos intermedios y tablas de debug.
- `--expected-csv`: CSV de posiciones esperadas.
- `--validation-model`: modelo YOLO de componentes.
- `--validation-conf`: confianza para validar componentes.
- `--max-dist-px`: distancia maxima permitida entre centro esperado y detectado.

## PCB Toma 2

`scripts/run_pcb_inspection_take2.py` trabaja con RGB y mapa de profundidad (`.npy`). Puede usar archivos existentes o capturar directamente desde una Intel RealSense. Despues de la homografia, corrige centros detectados usando profundidad y valida la geometria resultante.

Usar una imagen RGB y un mapa de profundidad existentes:

```bash
python scripts/run_pcb_inspection_take2.py --input data/dataset_comp/raw2/rgb/rgb_20260512_133605.png --z-map data/dataset_comp/raw2/depth_meters/depth_meters_20260512_133605.npy --output-dir results/pcb/toma_2
```

Procesar carpetas completas de RGB y profundidad. Los pares se emparejan por timestamp en el nombre de archivo, por ejemplo `20260512_133605`:

```bash
python scripts/run_pcb_inspection_take2.py --input data/dataset_comp/raw2/rgb --z-map data/dataset_comp/raw2/depth_meters --output-dir results/pcb/toma_2
```

Capturar desde RealSense y guardar la captura cruda junto con las salidas procesadas:

```bash
python scripts/run_pcb_inspection_take2.py --output-dir results/pcb/toma_2 --save-capture
```

Opciones utiles:

- `--fiducial-model`: modelo YOLO para detectar fiduciales.
- `--validation-model`: modelo YOLO de componentes.
- `--validation-conf`: confianza para componentes.
- `--camera-width`, `--camera-height`, `--camera-fps`: configuracion de RealSense.
- `--camera-matrix`, `--dist-coeffs`, `--intrinsics-size`: intrinsecos calibrados opcionales.
- `--pcb-depth-percentile`: percentil usado para estimar el plano de la PCB.
- `--top-component-percentile`: percentil usado para estimar la parte superior del componente.
- `--inner-ratio`: region central del bbox usada para estimar altura.
- `--max-height-m`: altura maxima razonable de componente.
- `--hide-error-plot`: oculta el plot de errores geometricos.

## LEDs

`scripts/run_led_inspection.py` comprueba la polaridad de un LED mediante analisis por contornos o por una ROI manual.

Analisis por contornos:

```bash
python scripts/run_led_inspection.py --file-path data/leds --file-name led_regular.jpg --analysis-type contour --expected-anode right
```

Analisis por ROI:

```bash
python scripts/run_led_inspection.py --file-path data/leds --file-name led_regular.jpg --analysis-type roi --roi 120,80,240,160 --expected-anode right
```

La salida imprime:

- `analysis_type`: metodo usado.
- `detected_anode`: lado detectado para el anodo (`right`, `left` o `unknown`).
- `expected_anode`: lado esperado.
- ultimo valor booleano: `True` si coincide, `False` si no coincide o no se pudo determinar.

## Dataset YOLO

Convertir anotaciones NDJSON a estructura YOLO:

```bash
python scripts/convert_ndjson_to_yolo.py --ndjson-path data/pcbs/annotations/ndjson/pcb01.ndjson --images-source-dir data/dataset_comp/raw1 --output-dir data/pcbs/datasets/yolo_pcb_toma_1
```

Esto crea:

- `images/train`, `images/val`, `images/test`
- `labels/train`, `labels/val`, `labels/test`
- `data.yaml`

## Gerber

Generar una imagen PNG combinando capas Gerber CSR y CSL:

```bash
python scripts/generate_gerber.py --input-dir data/pcbs/raw/pcb_toma_1/gerbers --output-dir data/pcbs/processed/pcb_toma_1/gerbers --background-color "#000000"
```

Localizar fiduciales en las esquinas de una imagen Gerber renderizada:

```bash
python scripts/find_fiducial_gerber.py --image-path data/pcbs/processed/pcb_toma_1/csr_csl_combinadas.png --roi-frac 0.10 --min-area 1
```

Crear el CSV de posiciones esperadas a partir de un dataset YOLO anotado sobre Gerber:

```bash
python scripts/create_expected_positions_from_gerber.py --data-yaml data/pcbs/datasets/gerber_expected_positions/data.yaml --output-csv data/pcbs/expected_positions_from_gerber.csv
```

## Notas

- Los comandos se muestran en una sola linea para que funcionen igual en PowerShell, `cmd.exe` y bash.
- Si se omite `--output-dir`, algunos scripts procesan en memoria y solo imprimen el estado.
- Para toma 2 con archivos, `--input` y `--z-map` deben ser ambos archivos o ambas carpetas.
- Para toma 2 con carpetas, los nombres deben contener un timestamp con formato `YYYYMMDD_HHMMSS`.
- Los modelos YOLO y las referencias Gerber deben existir en las rutas configuradas o pasarse explicitamente por argumentos.
