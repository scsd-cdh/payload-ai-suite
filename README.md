# Payload AI Suite
Collection of software tools for multispectral image analysis and model testing.

# Features
- Cross-reference FIRMS fire event/EoNet and query via Copernicus's process API.
- Run ResNet50 model on labeled (fire/no fire) data.
- Experiment tracking with automatic JSON config/results output
- CubeSat GSD simulation (10m Sentinel-2 → 85m degradation)
- Preprocess RGB-NIR algorithm with advanced fusion techniques
- Optional NIR channel support for RGB-NIR 4 channel tensor model.
- Cloud mask preprocessing to check cloud coverage threshold before wildfire inference.
- Image compression for satellite downlinking (AVIF and CCDS formats)
- NASA FIRMS integration for real-time fire data retrieval
- Sen2Fire dataset support for enhanced training data
- Multimodal quality control using Gemini 2.0 Flash
- Google Cloud Storage integration for scalable data management
- Automated cleanup utilities for dataset maintenance
- Progress tracking for batch processing operations

# Mission Goals
The underlying goal of this project is to illustrate the use of an embedded AI classification model for onboard wildfire detection. The inference provided by the model enables us to discard erroneous images and selectively downlink only successful captures.

Our operational goal is to detect medium fires (10-1,000 acres). These events represent a critical transition phase where intervention is still effective, but urgency is high. This targeted monitoring fills the gap between in-situ ground methods and “big players” like MODIS and VIIRS. Given our quality control calculations, medium fire targets are well within our system's capabilities. By reducing false positives, we aim to increase stakeholder confidence in alerts.

# Preprocess Methodology
For effective wildfire detection, we are using a multispectral RGB-NIR camera from Spectral Devices. This choice is based on the fact that the visible light spectrum (i.e., RGB) shares the same limitations as the human visual system when directly detecting fires. Incidental smoke severely limits the visual contrast of active flames, and fire emits far more energy in the IR spectrum.

It has been shown that NIR wavelengths between 830 nm and 1000 nm, captured by COTS camera sensors, provide statistically significant advantages in fire detection. As commonly employed in the field of robotics, our thesis is that the accuracy of our model will increase with an RGB-NIR fusion image as an input to improve feature detection.

## RGB-NIR Fusion Techniques
The preprocessing pipeline now includes two advanced fusion methods to combine RGB and NIR data:

1. **Enhanced Red Fusion**: Blends the NIR channel with the red channel using a weighted average (α=0.5), enhancing fire-related features while maintaining color balance.

2. **HSV Fusion**: Converts RGB to HSV color space and combines the NIR channel with the brightness (V) channel, preserving hue and saturation while enhancing intensity information.

These fusion techniques reduce the 4-channel input to 3 channels while retaining critical NIR information for improved fire detection.

If the `--use-nir` flag is used, preprocessing keeps NIR as a separate 4th channel (Blue, Green, Red, NIR) for R&D purposes. Every image must then have a real NIR band: RGB-only images are rejected with an error, so the current smoke, haze and `image_*` files cannot be used in this mode. In production, the input would be the raw bayer output of the multispectral camera.

**Note**: The `--use-nir` flag is not currently supported when using `--use-gcs` due to channel consistency requirements when streaming from Google Cloud Storage.

# MLOps Quality Control
To ensure the reliability and accuracy of our models in production, the MLOps pipeline incorporates new multimodal quality control (QC) checks. These checks are designed to validate the integrity and consistency of incoming data and model outputs across different modalities, preventing issues such as data drift, sensor anomalies, and model performance degradation. Gemini 2.0 Flash is used under the hood for these checks.

# Cloud Mask Preprocessing
The cloud mask functionality serves as a critical preprocessing step to assess cloud coverage before wildfire detection inference. Using OmniCloudMask models, the system:
- Classifies each pixel as Clear, Thin Cloud, Thick Cloud, or Cloud Shadow
- Calculates total cloud coverage percentage to determine image suitability
- Filters out heavily clouded images that would compromise wildfire detection accuracy
- Ensures only clear or minimally clouded images proceed to the wildfire CNN

This preprocessing step significantly improves the reliability of wildfire detection by preventing false negatives caused by cloud occlusion.

# Smoke Detection
A separate binary classifier (smoke vs. no smoke) is trained alongside the wildfire model. It uses the same ResNet50 backbone and ONNX export.

- **Data**: `smoke_*.tif` from `data/labeled/yes` (positive) and `haze_*.tif` from `data/labeled/no` (negative). These are RGB-only 256×256 images, so `--use-nir` is not supported, and `--degrade-gsd` should stay off because the images are already coarse.
- **Train**: `uv run python src/main.py --run-model --task smoke --epochs 12` (add `--use-mixed-res` for augmentation). The run writes `experiments/<id>/smoke_model_<id>.onnx`. Checkpoints go to `training_checkpoints/smoke/`.
- **Predict**: `uv run python src/main.py --predict <image-or-dir> --onnx-model experiments/<id>/smoke_model_<id>.onnx [--threshold 0.5]`
- **Output**: softmax over `["no_smoke", "smoke"]`. Index 1 is the smoke probability. The class order is also recorded under `class_names` in the experiment's `config.json`.

# Comparable Dataset
Fire, smoke and neither images must come from the same sensor and be stored the same way. Otherwise the model can learn the file type (size, bands, bit depth) instead of fire or smoke. The reference format is defined once in `src/dataset_spec.py`; its values are Sentinel-2 today and must be confirmed against the payload camera.

- **Reference format**: Sentinel-2 L2A, bands B08, B04, B03, B02 (stored as NIR, Red, Green, Blue), 512×512 px for a 10 × 10 km tile, raw 16-bit values (surface reflectance × 10000, no gain, no clipping), saved as 16-bit PNG.
- **Download**: `--copernicus-query` requests exactly this format, names each file `<geohash>_<YYYYMMDD>.png` and adds a row to `manifests/downloads.csv` (place, event and capture dates, offset, sensor, bands). Commit the manifest.
- **"Neither" candidates from the same places**: `--copernicus-query --time-offset-days -60` downloads the same fire locations 60 days earlier.
- **Labels**: a person labels the downloaded tiles by eye.
  1. `--make-previews data/eonet_fire_events data/firms_fire_events` writes viewable true-colour JPEG previews to `data/to_label/` (the stored 16-bit tiles look black in an image viewer). Tiles with no satellite pass in the capture window are skipped.
  2. Drag each preview into `data/to_label/fire/`, `smoke/` or `neither/`. Leave unsure, cloudy or broken ones where they are.
  3. `--add-labeled --labeled-dir data/labeled_s2 --labeler <name>` copies each sorted preview's original tile: fire to `yes/<name>.png`, smoke to `yes/smoke_<name>.png`, neither to `no/<name>.png`. Tiles that are not in the reference format, are mostly empty, or are already labelled as another class are refused. Every added tile is logged in `labels.csv`.
- **Training guard**: every `--run-model` runs the format-only shortcut test on the images it loaded, warns `SHORTCUT` if the file format predicts the class, and records the result in `config.json` (`dataset.format_shortcut_test`).
- **Audit**: `--audit-dataset` checks every image against the reference format, counts each class against `--class-target`, and tests whether the file format alone (no pixels) predicts the class. A `SHORTCUT` result means the dataset lets the model cheat. The full report goes to `experiments/audits/`.
- **Train on another folder**: `--run-model --labeled-dir data/labeled_s2 --split-file splits_s2.json`.
- **Outside test set**: `--evaluate data/labeled --onnx-model experiments/<id>/model_<id>.onnx` scores a model on a labeled folder it was not trained on and saves the report next to the model.

# File Structure
The project is organized as follows:

```
payload-ai-suite/
├── src/                    # Source code directory
│   ├── main.py             # CLI entry point for running tools and workflows.
│   ├── model.py            # VGG-based wildfire classification model implementation.
│   ├── fetch.py            # Core utilities for data fetching (NASA FIRMS, Copernicus, EONET).
│   ├── preprocess.py       # Preprocessing utilities for input data.
│   ├── postprocess.py      # Image compression utilities (AVIF, CCDS formats).
│   ├── mlops.py            # MLOps utilities including GCS integration and multimodal QC.
│   ├── cloud.py            # Cloud mask detection preprocessing for cloud coverage assessment.
│   ├── clean_up_files.py   # Utilities for cleaning duplicate and empty files.
│   ├── paths.py            # Path management utilities for consistent file access.
│   └── training_checkpoints/  # Model checkpoint storage
├── events/                 # Directory for storing event-related data.
│   └── categories.json     # EONET wildfire events data.
├── data/                   # Directory for storing downloaded data (e.g., images, multispectral data).
│   ├── labeled/            # Training data directory
│   │   ├── yes/            # Positive fire samples
│   │   └── no/             # Negative (no-fire) samples
│   ├── eonet_fire_events/  # EONET fire event imagery
│   ├── nasa_firms/         # NASA FIRMS data
│   └── sen2fire/           # Sen2Fire dataset
├── models/                 # Pre-trained models directory
│   └── zetane.onnx         # ONNX model for wildfire detection
├── progress_counter/       # Progress tracking for data processing
├── requirements.txt        # Python dependencies for the project.
├── README.md               # Project documentation.
└── CLAUDE.md               # Instructions for Claude Code AI assistant.
```

# Environment Variables
The following environment variables are required for the project to function correctly:

- `NASA_KEY`: Your NASA FIRMS API key for accessing wildfire data. Request one at https://firms.modaps.eosdis.nasa.gov/api/map_key/
- `CLIENT_ID`: Client ID for Copernicus Data Space Ecosystem. Check out https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Overview/Authentication.html
- `CLIENT_SECRET`: Client secret for Copernicus Data Space Ecosystem.
- `GEMINI_API_KEY`: API key for Gemini 2.0 Flash, used for multimodal quality control checks.

## Google Cloud Storage (Optional)
The project supports Google Cloud Storage for training data and image storage. If you don't have access to GCS:

1. **For Local Development**: The project works fully with local file storage by default. Simply omit the `--use-gcs` flag.
2. **For Production Access**: Contact the code owner to request service account access for cloud storage.

If you have GCS access, set these additional environment variables:
- `GCS_BUCKET_NAME`: The storage bucket name (provided by code owner)
- `GCS_PROJECT_ID`: The GCP project ID (provided by code owner)
- `GOOGLE_APPLICATION_CREDENTIALS`: Path to your service account JSON key file

# How to Build and Run

## Prerequisites
1. **Python**: Ensure Python 3.8 or higher is installed.
2. **uv**: Install uv package manager:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
3. **Dependencies**: Install the required Python packages:
   ```bash
   uv sync
   ```

## Running the CLI
The project provides a CLI interface via `main.py`. Use the following commands to run specific tools:

### General Usage
```bash
# From the project root directory:
python3 src/main.py [OPTIONS]

# Or using uv:
uv run src/main.py [OPTIONS]
```

### Available Options

#### Model Training
- `--run-model`: Run the wildfire classification model.
- `--epochs N`: Number of training epochs (default: 12)
- `--use-nir`: Enable the 4-channel (RGB+NIR) model (Note: Not supported when using `--use-gcs`)
- `--use-mixed-res`: Enable mixed resolution operations during training
- `--fusion-technique {enhanced_red,hsv,none}`: RGB-NIR fusion technique (default: enhanced_red)
- `--fusion-alpha FLOAT`: Alpha parameter for enhanced_red fusion, 0-1 (default: 0.5)
- `--degrade-gsd`: Degrade imagery to CubeSat GSD (~85m from 10m Sentinel-2)
- `--use-gcs`: Stream training data from Google Cloud Storage
- `--split-file PATH`: File that records which image is in train/validation/test (default: `splits.json`). Created on the first run and reused afterwards; commit it so everyone trains and tests on the same images. All images of one place (same 4-character geohash prefix) stay in one pile.
- `--resplit`: Rebuild the split file from the current data (the old one is kept as `.bak`)
- `--random-split`: Use the old random split (not grouped by place, not saved), e.g. to compare with older runs
- `--labeled-dir DIR`: Folder with `yes/` and `no/` to train on or audit (default: `data/labeled`)
- `--audit-dataset`: Check `--labeled-dir` for format differences between classes and class counts (see Comparable Dataset)
- `--class-target N`: Images wanted per class, reported by `--audit-dataset` (default: 150)
- `--evaluate DIR`: Score `--onnx-model` on a labeled folder it was not trained on

#### Data Acquisition
- `--nasa-firms`: Fetch data availability from NASA FIRMS API.
- `--eonet-crossref`: Fetch wildfire data from the EONET API and save it locally.
- `--copernicus-query`: Download Sentinel-2 tiles at FIRMS/EONET fire events in the reference format (see Comparable Dataset).
- `--time-offset-days N`: With `--copernicus-query`, move each capture window by N days (e.g. `-60` for the same places before the fire).
- `--coordinates MIN_LON MIN_LAT MAX_LON MAX_LAT`: Specify a bounding box for the query.
- `--time-range FROM TO`: Specify a time range for the query (e.g., `2023-01-01T00:00:00Z 2023-01-03T23:59:59Z`).
- `--batch-download`: Download images from Flickr using Selenium.
- `--process-sen2fire`: Convert Sen2Fire dataset to a state to be processed by the pipeline

#### MLOps & Quality Control
- `--multimodal-qc`: Run multimodal quality control checks using Gemini 2.0
- `--qc-path PATH`: Path to folder for QC processing (e.g., 'sen2fire/to_qc' or 'eonet_fire_events/to_process')
- `--cloud-mask`: Export OmniCloudMask models to ONNX and test cloud coverage assessment on labeled data
- `--upload-labeled`: Upload labeled data to GCS after running cleanup
- `--download-labeled`: Download labeled data from GCS to local filesystem

#### Other
- `--setup-auth`: Set up OAuth2 authentication for Copernicus.
- `--compress-image PATH`: Test CCDS compression on .NEF image

### Examples
1. **Run the wildfire classification model**:
   ```bash
   uv run src/main.py --run-model
   ```

2. **Training with CubeSat GSD simulation**:
   ```bash
   uv run src/main.py --run-model --degrade-gsd
   ```

3. **Training with custom epochs and mixed resolution**:
   ```bash
   uv run src/main.py --run-model --epochs 20 --use-mixed-res
   ```

4. **Training with HSV fusion technique**:
   ```bash
   uv run src/main.py --run-model --fusion-technique hsv --fusion-alpha 0.6
   ```

5. **Full training with all options**:
   ```bash
   uv run src/main.py --run-model --epochs 20 --use-mixed-res --degrade-gsd --fusion-technique enhanced_red
   ```

6. **Fetch wildfire data from the EONET API**:
   ```bash
   uv run src/main.py --eonet-crossref
   ```

7. **Query Sentinel data with a bounding box and time range**:
   ```bash
   uv run src/main.py --copernicus-query --coordinates -59.75 -19.91 -58.72 -19.06 --time-range 2023-01-01T00:00:00Z 2023-01-03T23:59:59Z
   ```

8. **Test cloud mask preprocessing on labeled data**:
   ```bash
   uv run src/main.py --cloud-mask
   ```
