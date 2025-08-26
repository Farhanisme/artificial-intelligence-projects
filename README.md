# Artificial Intelligence Experiments

Collection of final Machine Learning, Computer Vision and Natural Language Processing experiments. This README documents repository structure, per-module descriptions (models and algorithms), how to run each project, outputs, dependencies, and important technical notes.

---

## Repository overview

This workspace contains several independent experiments grouped by topic:

- Image classification with a convolutional neural network (CNN)
- Object detection using YOLOv8
- Natural language sentiment classification (Logistic Regression, Naive Bayes, SVM)
- K‑Means clustering experiments
- Classical supervised models: Decision Tree and Random Forest

Each module keeps its input data and final outputs in local subfolders. The repository is a research/experiment collection and the notebooks were used for training, evaluation and saving final artifacts.

---

## Top-level folder structure (final, canonical)

All paths below are relative to this folder (`c:\.vscode\artificialintelligence`).

- `cnn_image_classification/`
  - `img_clf.ipynb` — image classification notebook (CNN training and evaluation)
  - `dataset_image/` — raw images organized per class (example: `garfu/`, `sudu/`)

- `object-detection/`
  - `object_detection_yolov8_train.ipynb` — YOLOv8 training (Roboflow + ultralytics)
  - `realtime_detection.py` — realtime inference script (OpenCV + ultralytics)
  - `best.pt` — final trained YOLOv8 weights (model artifact)

- `nlp_sentiment/`
  - `dataset_sintetis_review.xlsx` — labeled text dataset (text, sentiment)
  - `nlp-logreg.ipynb`, `nlp-naive.ipynb`, `nlp-svm.ipynb` — notebooks for Logistic Regression, Naive Bayes, and SVM
  - `output/` — exported prediction files (Excel)

- `k-means_clustering/`
  - `dataset.csv` — tabular data used for clustering
  - `klustering.ipynb` — clustering notebook (K‑means experiments)
  - `output/` — cluster results, comparison spreadsheets and plots

- `decission_tree/` *(folder name preserved as final)*
  - `dataset.xlsx` — dataset used by Decision Tree notebook
  - `decision_tree.ipynb` — notebook running a Decision Tree workflow
  - `output/hasil_konsentrasi.xlsx` — exported predictions / result file

- `random_forest/`
  - `dataset.xlsx` — dataset used by Random Forest notebook
  - `random_forest.ipynb` — notebook that trains and evaluates a Random Forest model
  - `output/hasil_prediksi.xlsx` — final predictions exported to Excel


---

## Module-by-module technical description

Below each module is described in detail: data flow, model/algorithm, decisions made in the notebooks, produced outputs, and technical notes.

### 1) cnn_image_classification

- Goal: Train a convolutional neural network (CNN) to classify images into categories. Example classes in this repository: `garfu`, (and possibly `sudu`).

- Data flow / preprocessing:
  - Images loaded with OpenCV (`cv2.imread`) and resized to 256×256.
  - Converted to arrays with Keras `img_to_array`.
  - Normalization in the notebook divides pixel values by `225.0`. Note: standard convention uses `255.0`.
  - Labels encoded with `sklearn.preprocessing.LabelBinarizer`.
  - Data split using `train_test_split` (notebook defaults to a 90/10 split for train/test).
  - Data augmentation performed with `ImageDataGenerator` (rotations, shifts, shear, zoom, horizontal flips).

- Model architecture (notebook implementation):
  - Several `Conv2D` layers with ReLU activation and `MaxPooling2D` in sequence.
  - `Flatten` then one or more `Dense` layers.
  - Final output uses `Dense(1)` + `sigmoid` → binary classification setup.

- Training settings and outputs:
  - Optimizer: Adam.
  - Loss: `binary_crossentropy`.
  - Metrics: `accuracy`.
  - ModelCheckpoint is used to save the best model (if notebook cell is enabled to save the `.h5` file).
  - Notebook plots training/validation accuracy and loss.

- Notes & best-practice recommendations:
  - If you have more than two classes convert the final layer to `Dense(num_classes)` with `softmax` and use `categorical_crossentropy`.
  - Fix normalization from `225.0` to `255.0` for standard pixel scaling unless there is an intentional reason.
  - Filter-out unreadable/corrupt images before batching to avoid runtime errors.
  - For production or larger datasets, prefer `tf.data` pipeline or `flow_from_directory`.

### 2) object-detection (YOLOv8)

- Goal: Train and run a YOLOv8 detector for objects (project uses Roboflow dataset for 'garpu'/'sudu' detection).

- Components and flow:
  - `object_detection_yolov8_train.ipynb` downloads dataset via Roboflow (requires API key), prepares `data.yaml`, and calls `model.train(...)` from `ultralytics.YOLO`.
  - Training config in notebook: `epochs` (e.g., 100), `imgsz=640`, `batch=16`, and `pretrained=True` (uses a pretrained backbone).
  - Trained weights are exported as `best.pt` (already present in this repository).
  - `realtime_detection.py` provides a simple OpenCV script to load `best.pt` and run realtime detection on a webcam or video source. The script expects `ultralytics` and `torch` installed.

- Important notes:
  - Roboflow API key must be kept secret. Do not commit API keys to public repositories.
  - YOLO training requires GPU for practical performance. Inference can run on CPU but will be slower.
  - Model weights (`best.pt`) are large; consider Git LFS or upload them as release assets rather than committing raw into the repo.

### 3) nlp_sentiment

- Goal: Sentiment classification on Indonesian text (`netral`, `positif`, `negatif`). Three models implemented for comparison: Logistic Regression, Multinomial Naive Bayes, and SVM.

- Preprocessing:
  - Text stemming performed by Sastrawi stemmer.
  - Stopword removal is present in the notebooks but in some experiments it is disabled (the notebooks show both approaches). The final folder contains outputs for both with/without stopword removal.

- Feature extraction & models:
  - `CountVectorizer()` (bag-of-words) to convert text into token count vectors.
  - `nlp-logreg.ipynb` uses `LogisticRegression(max_iter=1000)`.
  - `nlp-naive.ipynb` uses `MultinomialNB()`.
  - `nlp-svm.ipynb` uses `SVC(kernel='linear')`.

- Evaluation & outputs:
  - `train_test_split(test_size=0.3)` used for holdout evaluation.
  - `classification_report` and confusion matrices are generated in notebooks.
  - Prediction results and combined true/predicted files are saved in `nlp_sentiment/output/` as Excel files.

- Notes:
  - Consider `TfidfVectorizer` and `n-grams` for improved performance.
  - Save trained vectorizers and models with `joblib`/`pickle` for later inference in scripts.

### 4) k-means_clustering

- Goal: Exploratory clustering of tabular data using K‑means, plus comparisons with supervised models.

- Flow:
  - `klustering.ipynb` loads `dataset.csv`, scales features (recommended), performs K selection methods (elbow / silhouette), fits K‑means, and exports assignments.
  - `output/` contains `Hasil_Kluster.xlsx`, visual `output.png`, and spreadsheets comparing clustering vs supervised predictions.

- Notes:
  - Scale features with `StandardScaler` before clustering.
  - Use PCA/t‑SNE for 2D visualizations to interpret clusters.

### 5) decission_tree

- Goal: Train a Decision Tree model for the provided tabular dataset and export the results.

- Details:
  - Notebook loads `dataset.xlsx`, selects feature columns and label column, splits data and fits `DecisionTreeClassifier()`.
  - Predictions and exported results are placed in `output/hasil_konsentrasi.xlsx`.

- Notes:
  - Consider pruning (max_depth, min_samples_leaf) and cross-validation to reduce overfitting.

### 6) random_forest

- Goal: Train and evaluate a Random Forest ensemble model on `dataset.xlsx` and export predictions.

- Flow & important detail:
  - Notebook pipeline shows `SimpleImputer` for missing values and `SMOTE` for oversampling the minority class, followed by `RandomForestClassifier(n_estimators=100)`.
  - Final predictions are exported to `output/hasil_prediksi.xlsx`.

- Critical note about SMOTE:
  - SMOTE must be applied only on training data (after `train_test_split`). Applying SMOTE on the entire dataset before splitting causes data leakage and artificially inflated performance. If the notebook applies SMOTE before splitting, treat results cautiously.


---

## How to run (concise instructions)

1. Create a Python virtual environment and install dependencies (PowerShell example):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Launch Jupyter and open notebooks:

```powershell
pip install jupyterlab
jupyter lab
```

3. Per-module quick commands:

- Image classification: open `cnn_image_classification/img_clf.ipynb`. Adjust `directory_root` to `cnn_image_classification/dataset_image` and run cells.
- Object detection (inference): ensure `best.pt` is present and run:
  ```powershell
  python object-detection\realtime_detection.py
  ```
  For training use the YOLOv8 notebook (requires Roboflow API key and GPU).
- NLP: open any notebook in `nlp_sentiment/` and run cells. Exported predictions are in `nlp_sentiment/output/`.
- Clustering / Decision Tree / Random Forest: open each notebook and run. Final exports are under each module's `output/` folder.

---

## Dependencies (high-level)

View a `requirements.txt` in the same folder with the libraries below (pin versions as needed in your environment):

```
numpy
pandas
scikit-learn
matplotlib
seaborn
opencv-python
tensorflow
keras
torch
ultralytics
roboflow
sastrawi
imbalanced-learn
openpyxl
jupyterlab
```

Note: `ultralytics`/`torch` are required only for object-detection/YOLO. `tensorflow` is required for CNN training. If you plan to run everything, install both; otherwise install only necessary stacks.

---

## Outputs (already present in repository)

- `cnn_image_classification/` — training checkpoints and plots may be inside the notebook outputs.
- `object-detection/best.pt` — final YOLOv8 weights.
- `nlp_sentiment/output/` — predictions spreadsheets.
- `k-means_clustering/output/`, `decission_tree/output/`, `random_forest/output/` — exported Excel results and visuals.

---

## Troubleshooting (common issues & fixes)

- Image reading errors: filter unreadable images (check `cv2.imread` return value) before adding to dataset arrays.
- Memory / OOM on training: reduce batch size, use smaller image size, or move to GPU-enabled instance.
- SMOTE misuse: apply SMOTE after `train_test_split` on training data only.
- YOLO fails to detect: verify `data.yaml` paths, label names, confidence threshold, and that inference weights match trained model.
