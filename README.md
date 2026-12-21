<div align="center">

# 🍎 Fruit Freshness Detector

**Upload a photo. Get the fruit, how fresh it is, and the reason why.**
👉 **[Try it live](https://vision-platform-dax.streamlit.app/)**

![Status](https://img.shields.io/badge/status-working%20prototype-orange)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Runs on CPU](https://img.shields.io/badge/runs%20on-CPU-success)
[![Live demo](https://img.shields.io/badge/live%20demo-open%20app-brightgreen)](https://vision-platform-dax.streamlit.app/)

[Features](#-features) · [Screenshots](#-screenshots) · [How it works](#-how-it-works) · [Results](#-results) · [Quick start](#-quick-start) · [Limitations](#-limitations) · [Roadmap](#-roadmap)

</div>

---

Built with free tools only: Google Colab and Kaggle for training, and a plain **Intel i3 laptop (no GPU, 8 GB RAM)** for running the app.

> [!NOTE]
> The output is an AI estimate. It is **not** a food-safety guarantee.

## ✨ Features

- 🔍 **Finds every fruit** in a photo, one box per fruit
- 🍌 **Names the fruit** (15 types) and says **fresh or rotten**, fruit by fruit
- 💯 **Freshness score (0-100)** for each fruit
- 🔥 **"Why this result?" heatmap** (Grad-CAM) that shows where the model looked
- 🛡️ **Says "no fruit found"** for photos of people or objects instead of making things up
- ⚠️ **Honest warnings**: low confidence, the two models disagree, fruit type uncertain, fruit type not evaluated
- ⬇️ **Downloads**: annotated image and CSV of the results
- 🧩 **Modular**: every model is a plug-in module behind one small interface
- 💻 **Runs on a laptop CPU** (about 0.2-0.5 s for a typical photo)

## 📸 Screenshots

| Overview | Result cards | "Why this result?" |
|---|---|---|
| ![App overview](docs/images/app-overview.png) | ![Result cards](docs/images/result-cards.png) | ![Grad-CAM heatmap](docs/images/gradcam.png) |

## 🧠 How it works

```mermaid
flowchart LR
    A[Photo] --> B["Fruit detector<br/>YOLOv8n, one class: fruit"]
    B -->|boxes| C[Crop each fruit]
    C --> D["Classifier<br/>MobileNetV3-Small"]
    D --> E["Fruit type<br/>Fresh or rotten<br/>Score + heatmap"]
    B -.->|both models unsure| X[Box dropped]
```

**Two small models, each doing one job:**

| Stage | Model | Job |
|---|---|---|
| 1. Detector | YOLOv8n, **one class: "fruit"** | Find where the fruits are. Trained with ~600 "no fruit" photos so it learns to stay quiet. |
| 2. Classifier | MobileNetV3-Small, two heads | For each crop: which fruit (15 types) and fresh or rotten. |

**Rejection rule:** a box is dropped only when *both* models are unsure about it (detector < 60% **and** fruit-type < 60%). This removed a false alarm on a pink vase while keeping real fruits.

**Freshness score:** the classifier's probability that the fruit is fresh, shown as 0-100. It is a model confidence, not a lab measurement.

**Three analysis modes**, so improvements can be compared side by side:

| Mode | What it is |
|---|---|
| `freshness` | The original v1 detector (16 classes: 8 fruits x fresh/rotten) |
| `pipeline` | v1 detector boxes + the new classifier on each crop |
| `pipeline_v2` | New one-class detector + classifier + rejection rule (**default**) |

## 📖 The story

<details>
<summary><b>How the project evolved (click to open)</b></summary>

**Phase 1: baseline (v1).** One YOLOv8n detector trained on a public dataset of 3,200 images (8 fruits x fresh/rotten = 16 classes). Held-out test: **mAP50 0.988**. It looked perfect.

**Phase 2: real photos broke it.** A pile of rotten apples was mostly missed, a grayscale apple became "fresh strawberry" at 84% confidence, and a portrait photo was labelled "rotten grape". Reasons: a *domain gap* (training photos were clean) and a *closed-set* detector that was never shown what "not a fruit" looks like. Raising the confidence threshold alone could not fix wrong classes.

**Phase 3: audit the data, split the job.**
- Chose **Freshness44** (40,980 images) to train a separate classifier.
- The audit found **augmented copies of the same photo** (for example `rotated_by_75_...`). A plain random split put about **20% of validation/test images in the training set too**.
- Rebuilt the split so copies of one photo always stay together, and removed near-duplicates (perceptual hash, including mirrored copies) from validation/test.
- Free Colab GPU and Google Drive became unreliable, so heavy training moved to **Kaggle**.

**Phase 4: the final system.**
- A one-class **fruit detector** trained with "no fruit" negatives.
- The **detect -> crop -> classify** pipeline (`pipeline_v2`) and the **rejection rule**.
- A cleaner UI with result cards, a **freshness score** and **Grad-CAM** explanations.
- Side-by-side comparison tooling (`compare_modes.py`).

</details>

## 📊 Results

> [!IMPORTANT]
> Numbers in the first three blocks come from held-out splits of the training datasets. They are **not** real-world accuracy. See the hand-checked photos further down and the [limitations](#-limitations).

<div align="center">

| 15 | 98.4% | 0% | 0.2-0.5 s |
|:-:|:-:|:-:|:-:|
| fruit types | fresh/rotten accuracy<br/>(3,582 held-out images) | false alarms on 60 held-out<br/>photos with no fruit (conf 0.50) | per photo on a<br/>laptop CPU |

</div>

### Classifier (Freshness44, cleaned test split)

| Metric | Value |
|---|---|
| Test images | 3,582 |
| Fruit-type accuracy | 98.5% |
| Fresh/rotten accuracy | 98.4% |
| Fresh recall / Rotten recall | 98.1% / 98.8% |

<details>
<summary><b>Per-fruit results</b></summary>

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

**Not evaluated:** Kaki, Papaya, Peach, Pear and Watermelon. The model was trained on them, but after near-duplicate cleaning **no validation or test images were left** for these five types (their images are very repetitive). Their accuracy is unknown, and the app shows a note when one of them is detected.

</details>

### One-class fruit detector

| Precision | Recall | mAP50 | mAP50-95 | False alarms (conf 0.25 / 0.50) |
|---|---|---|---|---|
| 0.947 | 0.918 | 0.963 | 0.784 | 3.3% / 0% (60 images) |

> [!WARNING]
> About 87% of the positive training images come from one Roboflow dataset that was exported with many augmented copies (roughly 25,000 images). It was split randomly per image, so copies of one photo probably landed in both training and test. The detector numbers are therefore probably **optimistic**. Re-splitting by original image name is on the roadmap.

### Hand-checked hard photos

Eight photos picked because they broke the first version, graded by hand (✅ right, ⚠️ partly right, ❌ wrong):

| Photo | v1 `freshness` | `pipeline` | `pipeline_v2` |
|---|---|---|---|
| Pile of rotting vegetables (not supported) | ❌ called it a fruit | ❌ called it a fruit | ✅ makes no claim |
| Two moldy strawberries | ❌ both "fresh" | ⚠️ both rotten, one named apple | ⚠️ found 1 of 2 (rotten) |
| Half-eaten rotten apple | ⚠️ rotten, named strawberry | ✅ | ✅ |
| Grayscale apples (one wrinkled) | ❌ called strawberry | ⚠️ apples | ⚠️ apples, state needs a closer look |
| Large pile of apples (~65) | ❌ 12 boxes, nearly all "fresh" | ❌ 12 boxes | ⚠️ 53 boxes, some names wrong |
| Portrait of a person | ❌ "rotten orange" | ❌ "fresh apple" 91% | ✅ nothing found |
| Pink 3D-printed vase | ✅ | ✅ | ✅ (needed the rejection rule) |
| Chocolate vase with tiny garnish | ✅ | ✅ | ✅ |
| **Score** | 2 ✅ · 1 ⚠️ · 5 ❌ | 3 ✅ · 2 ⚠️ · 3 ❌ | **5 ✅ · 3 ⚠️ · 0 ❌** |

This is a small, qualitative check, **not an accuracy number**. A bigger real-photo test is on the roadmap.

## 🚀 Quick start

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Put the weights in place (they are **not** stored in Git):

| File | Used by |
|---|---|
| `models/freshness_classifier.pt` | classifier |
| `models/detector/fruit_detector.pt` | one-class detector (`pipeline_v2`) |
| `modules/freshness/weights/best.pt` | v1 detector (`freshness`, `pipeline`) |

```bash
streamlit run app/app.py             # web app
uvicorn api.main:app --reload        # API docs at http://localhost:8000/docs
```

<details>
<summary><b>API example</b></summary>

```bash
curl -X POST "http://localhost:8000/predict/pipeline_v2?conf=0.5" -F "file=@photo.jpg"
```

Returns the boxes, labels, confidences and a fresh/rotten summary as JSON.

</details>

<details>
<summary><b>Command-line tools</b></summary>

```bash
python test_pipeline.py photo.jpg          # run a pipeline, save output_pipeline.jpg
python test_detector.py photo.jpg          # detector only
python test_classifier.py photo.jpg        # classify one fruit photo
python test_explain.py photo.jpg           # Grad-CAM heatmap
python inspect_photo.py photo.jpg          # confidences of every detection
python compare_modes.py data/failure_cases # all modes side by side + CSV
```

</details>

## 📁 Project structure

```
fruit-freshness-detector/
├── core/                      BaseModule, module registry, drawing and summary helpers
├── modules/
│   ├── freshness/             v1 YOLO detector (16 classes)
│   ├── freshness_classifier/  MobileNetV3-Small classifier + Grad-CAM
│   ├── fruit_detector/        one-class "fruit" detector
│   └── fruit_pipeline/        pipeline and pipeline_v2 (rejection rule, freshness score)
├── api/                       FastAPI endpoint
├── app/                       Streamlit app
├── notebooks/                 training notebooks
├── docs/                      results and images
├── compare_modes.py           side-by-side comparison of all modes
└── requirements.txt
```

Adding a new module (plant disease, waste sorting, ...) means writing one class that follows `BaseModule` and adding it to `core/registry.py`.

## 🚧 Limitations

- **The classifier is closed-set.** It always names one of its 15 fruits, so it should only see crops that the detector approved.
- **Vegetables are not supported** (tomato, potato, carrot, ...). They may be ignored or mistaken for fruit.
- **Domain gap.** Most training photos are clean. Messy markets, strong shadows, grayscale photos and piles of fruit are harder.
- **Five fruit types are unevaluated** (Kaki, Papaya, Peach, Pear, Watermelon).
- **Fungus-covered fruit can be missed** by the detector when it no longer looks like a fruit.
- **Crowded scenes** can produce a few wrong fruit names.
- The detector metrics are probably optimistic, and the rejection-rule thresholds were tuned on very few photos.
- Freshness is judged from the visible surface only.

## 🧭 Roadmap

- [x] Baseline detector, Streamlit app and FastAPI endpoint
- [x] Data audit: leakage found and fixed with a grouped split and near-duplicate cleaning
- [x] Classifier trained on Freshness44 (15 fruit types)
- [x] One-class detector trained with "no fruit" negatives
- [x] `pipeline_v2` with rejection rule, freshness score and Grad-CAM
- [x] Side-by-side comparison tool and hand-checked scorecard
- [ ] Deploy on Hugging Face Spaces (free CPU)
- [ ] Re-split detector data by original image name, add more hard negatives, retrain
- [ ] Classifier with vegetables (21 types) and a single-item mode
- [ ] Larger real-photo test set (30-50 photos) and a proper accuracy report
- [ ] Hindi and Gujarati interface text, faster batch classification
- [ ] Evaluate Kaki, Papaya, Peach, Pear and Watermelon on independent data

## 💡 Lessons learned

- A 98-99% score on a random split can be an illusion when the dataset contains copies of the same photo. Always check for leakage and test on real failure cases.
- A classifier's confidence is **not** a reliable "is this a fruit?" signal: it was 91% sure a portrait was an apple. The fix was a detector trained with negative examples.
- A detector with fixed classes needs "nothing here" examples, otherwise it labels everything as one of its classes.
- Free cloud tiers are unreliable for long jobs: keep notebooks reproducible and use background runs (Kaggle "Save & Run All").
- One small interface per model made it easy to add, compare and replace models.

## 🙏 Credits and licenses

| Data | Use | License / source |
|---|---|---|
| Roboflow "Object Detection on Fruits" (workspace `grounding-dino-project`), v10 | v1 detector, detector positives | CC BY 4.0 |
| Roboflow `zyhwp/fruit-c4mlc`, v1 | detector positives (all classes mapped to "fruit") | CC BY 4.0 |
| **Freshness44** (Kaggle `siavash93/freshness44`) | classifier | **CC-BY-SA-4.0**. Merged from five public datasets, described in the paper "Multi-Task NoisyViT for Enhanced Fruit and Vegetable Freshness Detection and Type Classification" |
| COCO 2017 validation images without food-related objects | "no fruit" negatives | Annotations CC BY 4.0; images come from Flickr under their own licenses ([terms](https://cocodataset.org/#termsofuse)) |
| Pretrained weights | YOLOv8n (Ultralytics, **AGPL-3.0**), MobileNetV3-Small (torchvision, ImageNet) | Check the licenses before commercial use or redistribution |

Please credit the dataset authors when you reuse this work. Model weights are not stored in this repository, and this repository does not have its own license yet.

<div align="center">

Made with free tools and a lot of debugging. 🍎

</div>
