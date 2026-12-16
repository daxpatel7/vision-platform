# Fruit Freshness Detector

Upload a photo of fruits and the app tells you **which fruit each one is** and whether it looks **fresh or rotten**.

It is built as a small, modular computer-vision platform using only free tools: Google Colab and Kaggle for training, and a plain Intel i3 laptop (no GPU, 8 GB RAM) for inference.

> **Status:** working prototype (13-16 Dec 2026). The output is an AI estimate, **not** a food-safety guarantee.

## Contents

1. [What it does](#what-it-does)
2. [Where we started (v1)](#where-we-started-v1)
3. [What went wrong and what we changed](#what-went-wrong-and-what-we-changed)
4. [Final system](#final-system)
5. [Results](#results)
6. [Datasets, credits and licenses](#datasets-credits-and-licenses)
7. [Project structure](#project-structure)
8. [Run it locally](#run-it-locally)
9. [Limitations](#limitations)
10. [Future work](#future-work)
11. [Lessons learned](#lessons-learned)

## What it does

```
Photo -> [1] Detector: where are the fruits?  (boxes)
      -> [2] Crop each box
      -> [3] Classifier: which fruit + fresh or rotten?
      -> Result cards, summary banner, annotated image, CSV download
```

* Works with 15 fruit types (apple, banana, grape, guava, jujube, kaki, lime, mango, orange, papaya, peach, pear, pomegranate, strawberry, watermelon).
* Runs on a CPU: about 0.2-0.5 s per photo on an Intel i3 laptop.
* Modular: every model is a module with the same interface (`BaseModule`), registered in one place, so new modules (plant disease, waste sorting, ...) can be added without touching the core.

## Where we started (v1)

The project was chosen from a list of 15 "upload an image, get an analysis" ideas: **Freshness Detection AI**.

Constraints from day one: no GPU on the laptop, so **training happens in the cloud (free GPU)** and **inference on CPU**.

**v1 (13 Dec 2026): one object detector.**

| Item | Value |
|---|---|
| Model | YOLOv8n (nano), transfer learning from COCO weights |
| Data | Roboflow "Object Detection on Fruits" v10: 3,200 images, 16 classes (8 fruits x fresh/rotten) |
| Fruits | apple, banana, grape, guava, jujube, orange, pomegranate, strawberry |
| Split | the download had only a train folder, so we made our own random split: 2,560 / 320 / 320 |
| Training | 40 epochs, about 1 hour on a free Colab T4 |
| Held-out test | precision 0.961, recall 0.972, **mAP50 0.988**, mAP50-95 0.904 |
| Speed | about 0.2-0.45 s per photo on the Intel i3 CPU |

On top of it we built a FastAPI endpoint and a Streamlit app. On paper v1 looked excellent.

## What went wrong and what we changed

Real photos told a different story. Timeline:

| Date | What happened |
|---|---|
| 13 Dec | Chose the project, designed the modular structure, trained v1 (above). |
| 14 Dec | Built the app and tested real photos. **Failures:** a pile of rotten apples was mostly missed or called "fresh-jujube"; a grayscale apple became "fresh-strawberry" at 84% confidence; a photo of a person was labelled "rotten-grape" (0.58). Reasons: *domain gap* (training photos were clean, real photos are not) and a *closed-set* detector (it was never taught what "not a fruit" looks like). Raising the confidence threshold alone could not fix wrong classes. |
| 14-15 Dec | Looked for better data. Chose **Freshness44** (40,980 images, fresh/rotten, many fruits) for a separate classifier. **Audit found a data-leak problem:** the dataset contains augmented copies (`rotated_by_75_...`, `saltandpepper_...`) of the same photo, and a plain random split put about **20% of validation/test images in the training set as well** (20.4% / 20.2%). We rebuilt the split so that copies of one original photo always stay together, and removed near-duplicates (perceptual hash, including mirrored copies) from validation/test. Colab's GPU quota and Google Drive became unreliable, so all heavy training moved to **Kaggle** (Save & Run All runs in the background). |
| 15 Dec | Trained the **multitask classifier** (fruit type + fresh/rotten). Built the detect -> crop -> classify **pipeline** and a cleaner **Streamlit UI** (result cards, summary banner, warnings, downloads). |
| 16 Dec | Trained a **one-class "fruit" detector** with ~600 "no fruit" negative images, so the detector only finds fruits and the classifier decides type and freshness. Added it as `pipeline_v2` next to the older modes for side-by-side comparison. The person photo that fooled v1 now gives "No fruit found". |

## Final system

| Stage | Model | Training data |
|---|---|---|
| Detector (`pipeline_v2`) | YOLOv8n, **one class: "fruit"** | Roboflow v10 + `zyhwp/fruit-c4mlc` (every class mapped to "fruit") + 600 COCO images without fruit/food as negatives |
| Classifier | MobileNetV3-Small, two heads (fruit type, fresh/rotten), ImageNet pretrained | Freshness44, 15 fruit types, grouped + stratified split, near-duplicates removed from validation/test |

The app has three analysis modes so improvements can be compared:

* `freshness` - the original v1 detector (16 classes)
* `pipeline` - v1 detector boxes + classifier on each crop
* `pipeline_v2` - new one-class detector + classifier (default)

Extra safety nets in the UI: low-confidence notes, a "the two models disagree" warning, an "uncertain fruit type" note, and a note for fruit types that could not be evaluated (see below).

## Results

All numbers come from held-out splits of the training datasets. **They are not real-world accuracy** (see the notes below each table).

### v1 detector (16 classes)

| Precision | Recall | mAP50 | mAP50-95 | Test images |
|---|---|---|---|---|
| 0.961 | 0.972 | 0.988 | 0.904 | 320 |

Looked great, but failed on real photos (see the timeline above).

### Classifier (Freshness44, cleaned test split)

| Metric | Value |
|---|---|
| Test images | 3,582 |
| Fruit type accuracy | 98.5% |
| Fresh/rotten accuracy | 98.4% |
| Fresh recall / Rotten recall | 98.1% / 98.8% |

Per fruit on the test split:

| Fruit | Test images | Fresh/rotten acc. | Fruit-type acc. |
|---|---|---|---|
| Apple | 774 | 0.952 | 0.934 |
| Banana | 715 | 0.990 | 1.000 |
| Grape | 56 | 0.982 | 1.000 |
| Guava | 255 | 0.996 | 0.992 |
| Jujube | 60 | 0.967 | 1.000 |
| Lime | 106 | 0.981 | 1.000 |
| Mango | 130 | 1.000 | 1.000 |
| Orange | 764 | 0.996 | 0.997 |
| Pomegranate | 510 | 0.992 | 1.000 |
| Strawberry | 212 | 1.000 | 1.000 |

**Not evaluated:** Kaki, Papaya, Peach, Pear and Watermelon. The model was trained on them, but after near-duplicate cleaning **no validation or test images were left** for these five types (their images are very repetitive). Their accuracy is unknown. The app shows a note when one of them is detected.

### One-class fruit detector (v2)

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.947 | 0.918 | 0.963 | 0.784 |

False alarms on 60 held-out photos that contain no fruit: **3.3% at confidence 0.25, 0% at confidence 0.50** (small sample).

**Caveat (important):** about 87% of the positive training images come from one Roboflow dataset that was exported with many augmented copies (roughly 25,000 images). We split it randomly per image, so copies of the same photo probably ended up in both training and test. The mAP numbers above are therefore probably **optimistic**. Plan: re-split by original image name and re-test on real photos (see Future work).

## Datasets, credits and licenses

| Data | Use | License / source |
|---|---|---|
| Roboflow "Object Detection on Fruits" (workspace `grounding-dino-project`), v10 | v1 detector; positives for the v2 detector | CC BY 4.0 |
| Roboflow `zyhwp/fruit-c4mlc`, v1 | positives for the v2 detector (all classes mapped to "fruit") | CC BY 4.0 |
| **Freshness44** (Kaggle `siavash93/freshness44`) | classifier | **CC-BY-SA-4.0**; merged from five public datasets, see the paper "Multi-Task NoisyViT for Enhanced Fruit and Vegetable Freshness Detection and Type Classification" |
| COCO 2017 validation images with no food-related objects | negative ("no fruit") examples | annotations CC BY 4.0; images come from Flickr under their individual licenses (https://cocodataset.org/#termsofuse) |
| Pretrained weights | YOLOv8n (Ultralytics, **AGPL-3.0**), MobileNetV3-Small (torchvision, ImageNet) | check the licenses before any commercial use or redistribution |

Please credit the dataset authors when you reuse this work. Model weights are **not** stored in this repository.

## Project structure

```
vision-platform/
├── core/                      BaseModule, module registry, drawing/summary helpers
├── modules/
│   ├── freshness/             v1 YOLO detector (16 classes)
│   ├── freshness_classifier/  MobileNetV3-Small multitask classifier
│   ├── fruit_detector/        one-class "fruit" detector (v2)
│   └── fruit_pipeline/        pipeline (v1 detector + classifier) and pipeline_v2
├── api/main.py                FastAPI: POST /predict/{module}
├── app/app.py                 Streamlit UI
├── notebooks/                 training notebooks (Colab v1, Kaggle classifier, Kaggle detector)
├── docs/results/              metrics, reports and figures
├── test_*.py                  small command-line checks
└── requirements.txt
```

## Run it locally

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Put the weights here (they are not in Git):

```
models/freshness_classifier.pt        classifier
models/detector/fruit_detector.pt     one-class detector (v2)
modules/freshness/weights/best.pt     v1 detector
```

```powershell
streamlit run app/app.py              # web UI
uvicorn api.main:app --reload         # API docs at http://localhost:8000/docs
python test_pipeline.py path\to\photo.jpg
```

## Limitations

* **The classifier is closed-set:** it always names one of its 15 fruits. It should only be used on crops from the detector, never on arbitrary photos.
* **Domain gap:** the datasets contain mostly clean photos. Messy markets, strong shadows, grayscale photos and piles of fruit are much harder (our own failure cases).
* Vegetables (tomato, potato, carrot, ...) are not supported and may be detected as fruit.
* Five fruit types are trained but unevaluated (see Results).
* Very small, crowded fruits (grapes, strawberries) get looser boxes.
* The detector metrics are probably optimistic (see the caveat above).
* Freshness is judged from the visible surface only. This is not a food-safety tool.

## Future work

1. Test all modes on a collection of real failure cases and a few real market photos, and report before/after numbers.
2. Re-split the detector data by original image name (Roboflow file names contain `.rf.<hash>` after the original name), balance the two sources, and retrain.
3. Evaluate Kaki, Papaya, Peach, Pear and Watermelon on an independent source.
4. Add a freshness score (0-100), Grad-CAM heatmaps, shelf-life hints and Hindi/Gujarati UI text.
5. Deploy on Hugging Face Spaces (free CPU).
6. Add new modules through the registry (plant health, waste sorting, ripeness).

## Lessons learned

* A 98-99% score on a random split can be an illusion when the dataset contains copies of the same photo. Always check for leakage and test on real failure cases.
* A detector with a fixed set of classes needs negative examples, otherwise it labels everything as one of its classes.
* Free cloud tiers are unreliable for long jobs: save results where they cannot disappear, keep notebooks reproducible, and use background runs (Kaggle "Save & Run All").
* Keeping each model behind one small interface made it easy to add, compare and replace models.
