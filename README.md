# 👕 H&M Fashion Recommendation System
### End-to-End AI Project with Python, Machine Learning & Streamlit

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-success)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Recommendation-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This project demonstrates the complete lifecycle of building a real-world **Fashion Recommendation System** using the official **H&M Personalized Fashion Recommendations** dataset from Kaggle.

The project covers everything from data cleaning and exploratory data analysis (EDA) to customer segmentation, recommendation systems, and deployment using **Streamlit**.

The recommendation engine combines multiple approaches, including:

- Popularity-Based Recommendation
- Content-Based Filtering (TF-IDF + Cosine Similarity)
- Collaborative Filtering (SVD)
- Hybrid Recommendation System

The project also includes an interactive Streamlit web application for exploring products and generating recommendations.

---

# 🚀 Live Demo

Coming Soon...

---

# 📺 YouTube Tutorial

Watch the complete tutorial on **Infometrics Labs**:

**https://www.youtube.com/@InfometricsLabs**

---

# 📂 Dataset

This project uses the official Kaggle competition dataset.

## Download Dataset

https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data

Due to GitHub file size limitations and Kaggle licensing, the dataset is **NOT included** in this repository.

---

# 📥 How to Download the Dataset

1. Visit the Kaggle competition page:

https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data

2. Sign in to your Kaggle account.

3. Join the competition and accept the competition rules.

4. Download the dataset.

5. Create the following folder inside the project:

```
data/
```

6. Place the following files inside it:

```
data/
├── articles.csv
├── customers.csv
└── transactions_train.csv
```

---

# 📊 Project Workflow

```
Business Understanding
        │
        ▼
Data Collection
        │
        ▼
Data Cleaning
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Feature Engineering
        │
        ▼
RFM Customer Segmentation
        │
        ▼
Recommendation Systems
        │
        ├── Popularity-Based
        ├── Content-Based
        ├── Collaborative Filtering
        └── Hybrid Recommendation
        │
        ▼
Model Evaluation
        │
        ▼
Streamlit Deployment
```

---

# 📈 Exploratory Data Analysis

The notebook contains over **20 professional visualizations**, including:

- Dataset Overview
- Missing Value Analysis
- Duplicate Analysis
- Customer Age Distribution
- Monthly Transaction Trends
- Sales Channel Analysis
- Top Product Categories
- Product Group Distribution
- Department Analysis
- Colour Distribution
- Revenue Trends
- Product Revenue Analysis
- Customer Purchase Behaviour
- RFM Customer Segmentation
- Customer Segment Distribution

---

# 🧠 Recommendation Models

## ⭐ Popularity-Based Recommendation

Recommends the most frequently purchased products.

---

## ⭐ Content-Based Recommendation

Uses

- TF-IDF
- Product Metadata
- Cosine Similarity

to recommend similar fashion products.

---

## ⭐ Collaborative Filtering

Built using

- User-Item Matrix
- Matrix Factorization (SVD)

to learn customer preferences.

---

## ⭐ Hybrid Recommendation

Combines

- Popularity-Based Filtering
- Content-Based Filtering
- Collaborative Filtering

to improve recommendation quality.

---

# 👥 Customer Segmentation

Customers are segmented using **RFM Analysis**:

- Champions
- Loyal Customers
- Potential Loyalists
- New Customers
- Needs Attention
- At Risk
- Lost Customers

---

# 📊 Model Evaluation

The recommendation models are evaluated using ranking metrics including:

- Precision@10
- Recall@10
- Hit Rate@10
- MAP@10
- NDCG@10

---

# 🌐 Streamlit Application

The interactive web application includes:

- 🏠 Home Dashboard
- 📊 Dataset Overview
- 🔥 Popular Products
- 👕 Similar Products
- 👤 Customer Recommendations
- 📈 RFM Segmentation
- ℹ About Page

---

# 📁 Project Structure

```
H-M-Fashion-Recommendation-System/

│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── H&M_Fashion_Recommendation_System.ipynb
│
├── data/
│   ├── articles.csv
│   ├── customers.csv
│   └── transactions_train.csv
│
└── images/
```

---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/Debodip-cloud/H-M-Fashion-Recommendation-System.git
```

Move into the project

```bash
cd H-M-Fashion-Recommendation-System
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run Streamlit

```bash
streamlit run app.py
```

If Streamlit is not recognized:

```bash
python -m streamlit run app.py
```

---

# 💻 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Cosine Similarity
- Truncated SVD
- Matplotlib
- Streamlit

---

# 📷 Screenshots

Add screenshots of:

- Dashboard
- Popular Products
- Similar Products
- Customer Recommendations
- RFM Dashboard

inside an **images/** folder.

---

# ⭐ Future Improvements

- Deep Learning Recommendation Models
- LightFM
- Neural Collaborative Filtering
- Product Image Embeddings
- Explainable AI Recommendations
- Real-Time Recommendation API
- Docker Deployment
- Cloud Deployment (Streamlit Cloud)

---

# 🤝 Contributing

Contributions, issues, and feature requests are welcome.

Feel free to fork the repository and submit a pull request.

---

# 👨‍💻 Author

**Debodip Chowdhury**

LinkedIn:
https://www.linkedin.com/in/debodipchowdhury/

GitHub:
https://github.com/Debodip-cloud

YouTube:
https://www.youtube.com/@InfometricsLabs

Buy Me a Coffee:
https://buymeacoffee.com/cdebodip8

---

# ⭐ Support

If you found this project useful, please consider:

⭐ Starring this repository

👍 Liking the YouTube video

📢 Sharing the project with others

☕ Supporting the channel on Buy Me a Coffee

Your support helps create more free AI, Machine Learning, Data Science, Python, Cloud Computing, and end-to-end project tutorials.

---

# 📜 License

This project is licensed under the MIT License.
