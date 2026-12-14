# 🚀 News Scraping & Classification — Aravot.am

A Machine Learning & NLP project that scrapes Armenian news headlines from [Aravot.am](https://www.aravot.am/) and classifies them by category.
The project implements two different web scraping approaches (**BeautifulSoup** and **Selenium**) paired with **TF-IDF** and **XGBoost Classifier** tuned via **GridSearchCV**.

## 📌 Project Overview

The goal is to automatically collect news headlines from the **Politics** and **Sports** sections of Aravot.am and build a text classification model to predict each headline's category.

- **Target variable:** `category` (Politics / Sports)

## ⚙️ Data Collection & Preprocessing

- **BeautifulSoup (`ProjectAboutWeb.ipynb`):** Scraped headlines across 10 pages per category using `requests` and `BeautifulSoup`.
- **Selenium (`ProjectSelenium.ipynb`):** Scraped headlines across 4 pages per category using `Selenium` (`Chrome WebDriver`).
- Encoded target labels using `LabelEncoder`.
- Transformed text headlines into numerical features using `TfidfVectorizer` (`max_features=300`, `max_df=0.8`).

## 🤖 Model Development

**Algorithm:** `Pipeline` (`TfidfVectorizer` + `XGBClassifier`)

Hyperparameter tuning was performed using `GridSearchCV`:
- 6 hyperparameter combinations (`n_estimators`, `max_depth`).
- 2-fold cross-validation.
- 12 total model fits.

## 🛠️ Technologies

Python · Pandas · NumPy · Requests · BeautifulSoup · Selenium · Scikit-learn · XGBoost · Jupyter Notebook

## 📊 Results

Evaluated model performance on the test set using `classification_report`:
- **`ProjectAboutWeb.ipynb` (80/20 split):** 99% test accuracy
- **`ProjectSelenium.ipynb` (70/30 split):** 90% test accuracy

## 📁 Project Structure

```text
news-scraping-ml/
├── ProjectAboutWeb.ipynb
├── ProjectSelenium.ipynb
└── README.md
