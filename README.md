# 🔍 Fake News Detector

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/NLP-TF--IDF-blueviolet?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">
  A machine-learning web app that classifies news articles as <strong>Real</strong> or <strong>Fake</strong> using NLP and classical ML models, deployed with a sleek dark-themed Streamlit interface.
</p>

---

## 📸 Demo

> _Screenshot placeholder — add a screenshot of the running app here._

---

## ✨ Features

- 📰 **Paste any news article** and get an instant **Real / Fake** verdict
- 📊 **Confidence score** displayed for every prediction
- 🔢 **Probability breakdown** — see exact fake vs. real percentages side-by-side
- ⚡ **Works with multiple classifier types**: models with `predict_proba` (LR, NB) *and* `decision_function` (Passive Aggressive, SVM) are both supported
- 🎨 **Dark-themed UI** with custom CSS (Syne + Inter fonts, animated buttons)

---

## 🗂️ Project Structure

```
Fake_News_Detection/
├── app.py                          # Streamlit web application
├── fake-news-detection-nlp.ipynb   # Full ML pipeline (training notebook)
├── model.pkl                       # Serialised best-performing model
├── vectorizer.pkl                  # Fitted TF-IDF vectoriser
├── requirements.txt                # Python dependencies
└── README.md
```

---

## 🧠 Machine Learning Pipeline

### Dataset
The models are trained on the **[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)** by Clément Bisaillon (Kaggle).

| File       | Content              |
|------------|----------------------|
| `Fake.csv` | Fake news articles   |
| `True.csv` | Genuine news articles|

### Text Preprocessing
Before vectorisation, each article is cleaned with the following pipeline:

1. Lowercase conversion
2. Remove content inside square brackets `[...]`
3. Strip URLs (`http://`, `www.`)
4. Remove HTML tags
5. Strip punctuation
6. Collapse newlines into spaces
7. Remove tokens that contain digits
8. Normalise whitespace

### TF-IDF Vectorisation

| Parameter      | Value                 | Rationale                              |
|----------------|-----------------------|----------------------------------------|
| `max_features` | 10 000                | Keeps vocabulary manageable            |
| `stop_words`   | `'english'`           | Removes non-discriminative words       |
| `ngram_range`  | `(1, 2)`              | Captures single words & 2-word phrases |
| `sublinear_tf` | `True`                | Log-normalises term frequencies        |

> **Data-leakage prevention**: The vectoriser is `fit_transform`-ed on the training split only; the test set is `transform`-ed exclusively.

### Models Compared

| Model                         | Notes                               |
|-------------------------------|-------------------------------------|
| Logistic Regression           | `C=1.0`, `solver='lbfgs'`          |
| Passive Aggressive Classifier | `C=0.1`, `max_iter=50`             |
| Multinomial Naive Bayes       | `alpha=0.1`                        |

The notebook automatically selects the **best-performing model** by accuracy on the 20 % held-out test set and serialises it to `model.pkl`.

### Train / Test Split
- **80 %** training · **20 %** testing
- Stratified split to preserve class distribution (`stratify=y`)
- `random_state=42` for reproducibility

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher

### 1 — Clone the repository

```bash
git clone https://github.com/<your-username>/Fake_News_Detection.git
cd Fake_News_Detection
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Run the app

```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**.

---

## 📓 Re-training the Model

Open `fake-news-detection-nlp.ipynb` in **Kaggle** (recommended) or locally with Jupyter.

1. Make sure the Kaggle dataset `clmentbisaillon/fake-and-real-news-dataset` is attached.
2. Run all cells — the notebook will train three classifiers, display evaluation metrics, and save the best model.
3. Download `model.pkl` and `vectorizer.pkl` and place them in the project root.

---

## 📦 Dependencies

| Package        | Purpose                        |
|----------------|--------------------------------|
| `streamlit`    | Web UI framework               |
| `scikit-learn` | ML models, TF-IDF, evaluation  |
| `pandas`       | Data loading and manipulation  |
| `numpy`        | Numerical operations           |

Install all at once:
```bash
pip install streamlit scikit-learn pandas numpy
```

---

## 📊 Model Evaluation

After training, the notebook produces:

- ✅ **Classification report** — precision, recall, F1-score per class
- 📉 **Confusion matrix** heatmap
- 📊 **Model comparison bar chart** (all three models)
- 🔑 **Top-20 most influential words** for FAKE and REAL labels (Logistic Regression)

---

## 🤝 Contributing

Contributions are welcome!

```
1. Fork the repo
2. Create a feature branch  git checkout -b feature/your-feature
3. Commit your changes      git commit -m "feat: add your feature"
4. Push to your branch      git push origin feature/your-feature
5. Open a Pull Request
```

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- **Dataset**: [Clément Bisaillon](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) on Kaggle
- **Framework**: [Streamlit](https://streamlit.io/) — the fastest way to build ML web apps
- **ML Library**: [scikit-learn](https://scikit-learn.org/)

---

<p align="center">Made with ❤️ using Python & Streamlit</p>
