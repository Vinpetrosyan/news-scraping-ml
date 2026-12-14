# News Scraping & Classification (Aravot.am)

This repository demonstrates an end-to-end NLP classification workflow using news headlines scraped from [Aravot.am](https://www.aravot.am/) across two categories (**Politics** and **Sports**). The same classification task is implemented using two different web scraping approaches: **BeautifulSoup** and **Selenium**.

## Project Structure

| File | Scraping Tool | Model & Vectorizer | Split | Test Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| `ProjectAboutWeb.ipynb` | `requests` + `BeautifulSoup` | `TfidfVectorizer` + `XGBClassifier` (`GridSearchCV`) | 80/20 | 99% |
| `ProjectSelenium.ipynb` | `Selenium` (`Chrome WebDriver`) | `TfidfVectorizer` + `XGBClassifier` (`GridSearchCV`) | 70/30 | 90% |

## Workflow

1. **Data Collection**: Scrapes Armenian news headlines from the Politics and Sports sections of `aravot.am` across multiple pages.
2. **Preprocessing**: Encodes target labels using `LabelEncoder` and converts text headlines into numerical features with `TfidfVectorizer` (`max_features=300`, `max_df=0.8`).
3. **Modeling & Tuning**: Trains an `XGBClassifier` inside a scikit-learn `Pipeline` and tunes hyperparameters (`n_estimators`, `max_depth`) using `GridSearchCV`.
4. **Evaluation**: Evaluates model performance on the test set using `classification_report`.

## Technologies Used

* **Python**
* **Web Scraping**: `requests`, `BeautifulSoup4`, `Selenium`
* **Data & ML**: `pandas`, `numpy`, `scikit-learn`, `xgboost`
