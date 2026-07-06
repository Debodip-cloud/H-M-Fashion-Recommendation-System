import os
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="H&M Fashion Recommendation System",
    page_icon="👕",
    layout="wide"
)

DATA_PATH = "data"

@st.cache_data
def load_data():
    articles = pd.read_csv(os.path.join(DATA_PATH, "articles.csv"))
    customers = pd.read_csv(os.path.join(DATA_PATH, "customers.csv"))
    transactions = pd.read_csv(os.path.join(DATA_PATH, "transactions_train.csv"))

    transactions["t_dat"] = pd.to_datetime(transactions["t_dat"])

    return articles, customers, transactions


articles, customers, transactions = load_data()

st.title("👕 H&M Fashion Recommendation System")
st.write("End-to-End Fashion Recommendation App using Python, Machine Learning and Streamlit")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset Overview",
        "Popular Products",
        "Similar Products",
        "Customer Recommendations",
        "RFM Segmentation",
        "About"
    ]
)

# --------------------------------------------------
# Helper functions
# --------------------------------------------------

@st.cache_data
def get_popular_products(transactions, articles, top_n=20):
    popular = (
        transactions["article_id"]
        .value_counts()
        .reset_index()
    )

    popular.columns = ["article_id", "purchase_count"]

    popular = popular.merge(
        articles[
            [
                "article_id",
                "prod_name",
                "product_type_name",
                "product_group_name",
                "colour_group_name",
                "department_name"
            ]
        ],
        on="article_id",
        how="left"
    )

    return popular.head(top_n)


@st.cache_data
def prepare_content_model(articles):
    articles_content = articles.copy()

    articles_content["detail_desc"] = articles_content["detail_desc"].fillna("")

    articles_content["content_features"] = (
        articles_content["prod_name"].astype(str) + " " +
        articles_content["product_type_name"].astype(str) + " " +
        articles_content["product_group_name"].astype(str) + " " +
        articles_content["colour_group_name"].astype(str) + " " +
        articles_content["department_name"].astype(str) + " " +
        articles_content["garment_group_name"].astype(str) + " " +
        articles_content["detail_desc"].astype(str)
    )

    # Use a smaller sample for fast Streamlit performance
    articles_sample = articles_content.sample(
        n=min(20000, len(articles_content)),
        random_state=42
    ).reset_index(drop=True)

    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = tfidf.fit_transform(articles_sample["content_features"])

    article_to_index = pd.Series(
        articles_sample.index,
        index=articles_sample["article_id"]
    ).drop_duplicates()

    return articles_sample, tfidf_matrix, article_to_index


articles_sample, tfidf_matrix, article_to_index = prepare_content_model(articles)


def recommend_similar_products(article_id, top_n=10):
    if article_id not in article_to_index:
        return pd.DataFrame()

    idx = article_to_index[article_id]

    scores = cosine_similarity(
        tfidf_matrix[idx],
        tfidf_matrix
    ).flatten()

    similar_indices = scores.argsort()[::-1][1:top_n + 1]

    results = articles_sample.iloc[similar_indices][
        [
            "article_id",
            "prod_name",
            "product_type_name",
            "product_group_name",
            "colour_group_name",
            "department_name"
        ]
    ].copy()

    results["similarity_score"] = scores[similar_indices]

    return results


def recommend_for_customer(customer_id, top_n=10):
    customer_history = transactions[
        transactions["customer_id"] == customer_id
    ]["article_id"].unique()

    if len(customer_history) == 0:
        return get_popular_products(transactions, articles, top_n)

    last_article = customer_history[-1]

    similar = recommend_similar_products(last_article, top_n)

    if similar.empty:
        return get_popular_products(transactions, articles, top_n)

    return similar


# --------------------------------------------------
# Pages
# --------------------------------------------------

if menu == "Home":
    st.header("🏠 Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Articles", f"{articles['article_id'].nunique():,}")
    col2.metric("Total Customers", f"{customers['customer_id'].nunique():,}")
    col3.metric("Total Transactions", f"{len(transactions):,}")

    st.markdown("""
    This project builds a fashion recommendation system using the H&M Personalized Fashion Recommendations dataset.

    The app includes:

    - Popular product recommendations
    - Content-based similar product recommendations
    - Customer-based recommendations
    - RFM customer segmentation
    - Interactive retail analytics dashboard
    """)

elif menu == "Dataset Overview":
    st.header("📊 Dataset Overview")

    st.subheader("Articles Dataset")
    st.dataframe(articles.head())

    st.subheader("Customers Dataset")
    st.dataframe(customers.head())

    st.subheader("Transactions Dataset")
    st.dataframe(transactions.head())

elif menu == "Popular Products":
    st.header("🔥 Most Popular Products")

    top_n = st.slider("Select number of products", 5, 50, 20)

    popular_products = get_popular_products(transactions, articles, top_n)

    st.dataframe(popular_products)

    st.bar_chart(
        popular_products.set_index("prod_name")["purchase_count"]
    )

elif menu == "Similar Products":
    st.header("👕 Similar Product Recommendation")

    product_name = st.selectbox(
        "Choose a product",
        articles_sample["prod_name"].dropna().unique()
    )

    selected_article = articles_sample[
        articles_sample["prod_name"] == product_name
    ]["article_id"].iloc[0]

    st.write("Selected Article ID:", selected_article)

    recommendations = recommend_similar_products(selected_article, top_n=10)

    st.subheader("Recommended Similar Products")
    st.dataframe(recommendations)

elif menu == "Customer Recommendations":
    st.header("👤 Customer-Based Recommendations")

    customer_id = st.selectbox(
        "Choose a customer",
        transactions["customer_id"].drop_duplicates().head(5000)
    )

    st.write("Selected Customer ID:", customer_id)

    history = transactions[
        transactions["customer_id"] == customer_id
    ].merge(
        articles[["article_id", "prod_name", "product_type_name", "colour_group_name"]],
        on="article_id",
        how="left"
    ).tail(10)

    st.subheader("Recent Customer Purchases")
    st.dataframe(history)

    st.subheader("Recommended Products")
    recs = recommend_for_customer(customer_id, top_n=10)
    st.dataframe(recs)

elif menu == "RFM Segmentation":
    st.header("📈 RFM Customer Segmentation")

    snapshot_date = transactions["t_dat"].max() + pd.Timedelta(days=1)

    rfm = (
        transactions.groupby("customer_id")
        .agg({
            "t_dat": lambda x: (snapshot_date - x.max()).days,
            "article_id": "count",
            "price": "sum"
        })
        .reset_index()
    )

    rfm.columns = ["customer_id", "Recency", "Frequency", "Monetary"]

    rfm["Segment"] = pd.qcut(
        rfm["Frequency"].rank(method="first"),
        q=4,
        labels=["Low Value", "Medium Value", "High Value", "VIP"]
    )

    st.dataframe(rfm.head(100))

    segment_counts = rfm["Segment"].value_counts()

    st.subheader("Customer Segment Distribution")
    st.bar_chart(segment_counts)

elif menu == "About":
    st.header("ℹ About This Project")

    st.markdown("""
    **Project:** H&M Fashion Recommendation System  
    **Author:** Debodip Chowdhury  
    **YouTube Channel:** Infometrics Labs  

    This application demonstrates an end-to-end recommendation system workflow:

    - Data cleaning
    - Exploratory data analysis
    - RFM segmentation
    - Popularity-based recommendations
    - Content-based recommendations
    - Customer-level recommendations
    - Streamlit deployment
    """)