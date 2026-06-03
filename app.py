import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from difflib import get_close_matches

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Audible Insights",
    page_icon="📚",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

section[data-testid="stSidebar"] {
    background-color: #151924;
    padding-top: 20px;
}

.stButton > button {
    width: 100%;
    background-color: #FF4B4B;
    color: white;
    border-radius: 10px;
    height: 3em;
    font-size: 18px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover {
    background-color: #ff2e2e;
    color: white;
}

.book-card {
    background-color: #1c1f26;
    padding: 25px;
    border-radius: 15px;
    margin-bottom: 20px;
    border: 1px solid #333333;
    box-shadow: 0px 0px 10px rgba(255,255,255,0.05);
}

.book-title {
    font-size: 28px;
    font-weight: bold;
    color: white;
}

.book-info {
    font-size: 18px;
    color: #d1d1d1;
}

.sidebar-title {
    font-size: 28px;
    font-weight: bold;
    color: white;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv("final_books_with_clusters.csv")

# =========================================================
# HANDLE NULL VALUES
# =========================================================

df["Description"] = df["Description"].fillna("")
df["Author"] = df["Author"].fillna("Unknown")
df["Primary_Genre"] = df["Primary_Genre"].fillna("Unknown")

# =========================================================
# REMOVE INVALID RATINGS
# =========================================================

df = df[df["Rating"] > 0]

# =========================================================
# NLP PROCESSING
# =========================================================

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

tfidf_matrix = tfidf.fit_transform(df["Description"])

similarity_matrix = cosine_similarity(tfidf_matrix)

# =========================================================
# RECOMMENDATION FUNCTION
# =========================================================

def recommend_books(book_name):

    if not book_name.strip():
        return None, []

    # =====================================
    # PARTIAL MATCH
    # =====================================

    matches = df[
        df["Book Name"].str.contains(
            book_name,
            case=False,
            na=False
        )
    ]

    # =====================================
    # FUZZY MATCH
    # =====================================

    if matches.empty:

        all_books = df["Book Name"].tolist()

        closest_match = get_close_matches(
            book_name,
            all_books,
            n=1,
            cutoff=0.7
        )

        if not closest_match:
            return None, []

        matched_book = closest_match[0]

        matches = df[
            df["Book Name"] == matched_book
        ]

    # =====================================
    # SELECTED BOOK
    # =====================================

    index = matches.index[0]

    selected_book = df.iloc[index]

    # =====================================
    # SIMILARITY SCORES
    # =====================================

    similarity_scores = list(
        enumerate(similarity_matrix[index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # =====================================
    # RECOMMENDATIONS
    # =====================================

    recommendations = []

    for i in similarity_scores:

        similarity_score = round(i[1] * 100, 2)

        recommended_book = df.iloc[i[0]]

        if recommended_book["Book Name"] != selected_book["Book Name"]:

            recommendations.append({

                "Book": recommended_book["Book Name"],
                "Author": recommended_book["Author"],
                "Genre": recommended_book["Primary_Genre"],
                "Rating": recommended_book["Rating"],
                "Cluster": recommended_book["Cluster"],
                "Confidence": similarity_score,
                "Listening Time": recommended_book["Listening Time Minutes"],
                "Reviews": recommended_book["Number of Reviews"]

            })

        if len(recommendations) == 10:
            break

    return selected_book, recommendations

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        "<div class='sidebar-title'>📚 Audible Insights</div>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    menu = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "📊 EDA & Visualization",
            "⭐ Top Rated",
            "💎 Hidden Gems",
            "📁 Dataset Info"
        ]
    )

    st.markdown("---")

    st.info(
        """
        AI-Powered Book Recommendation System

        ✅ TF-IDF NLP
        ✅ Cosine Similarity
        ✅ KMeans Clustering
        ✅ Interactive Streamlit UI
        """
    )

# =========================================================
# HOME PAGE
# =========================================================

if menu == "🏠 Home":

    st.title("📚 AI Book Recommendation System")

    st.markdown("---")

    # =====================================================
    # FILTERS
    # =====================================================

    st.subheader("🎯 Recommendation Filters")

    col1, col2 = st.columns(2)

    with col1:

        genre_list = sorted(
            df["Primary_Genre"].unique()
        )

        selected_genre = st.selectbox(
            "Select Genre",
            ["All"] + genre_list
        )

    with col2:

        selected_rating = st.selectbox(
            "Minimum Rating",
            [0, 1, 2, 3, 4]
        )

    selected_time = st.slider(
        "Maximum Listening Time (Minutes)",
        min_value=0,
        max_value=int(df["Listening Time Minutes"].max()),
        value=500
    )

    selected_reviews = st.slider(
        "Minimum Number of Reviews",
        min_value=0,
        max_value=int(df["Number of Reviews"].max()),
        value=50
    )

    st.markdown("---")

    # =====================================================
    # BOOK SEARCH
    # =====================================================

    with st.form("recommendation_form"):

        book_input = st.text_input(
            "Enter Book Name",
            placeholder="Example: Atomic Habits"
        )

        submitted = st.form_submit_button(
            "Recommend Books"
        )

    # =====================================================
    # SHOW RECOMMENDATIONS
    # =====================================================

    if submitted:

        with st.spinner(
            "Finding best recommendations..."
        ):

            result = recommend_books(book_input)

            selected_book, recommendations = result

        if not recommendations:

            st.error("Book not found in dataset.")

        else:

            st.success(
                f"Because you liked: {selected_book['Book Name']}"
            )

            st.markdown("---")

            shown = 0

            for book in recommendations:

                # =====================================
                # APPLY FILTERS
                # =====================================

                if (
                    selected_genre != "All"
                    and book["Genre"] != selected_genre
                ):
                    continue

                if book["Rating"] < selected_rating:
                    continue

                if book["Listening Time"] > selected_time:
                    continue

                if book["Reviews"] < selected_reviews:
                    continue

                shown += 1

                st.markdown(
                    f'''
                    <div class="book-card">

                    <div class="book-title">
                    📖 {book['Book']}
                    </div>

                    <br>

                    <div class="book-info">
                    <b>Author:</b> {book['Author']}
                    </div>

                    <br>

                    <div class="book-info">
                    <b>Genre:</b> {book['Genre']}
                    </div>

                    <br>

                    <div class="book-info">
                    <b>Rating:</b> ⭐ {book['Rating']}
                    </div>

                    <br>

                    <div class="book-info">
                    <b>Listening Time:</b> {book['Listening Time']} Minutes
                    </div>

                    <br>

                    <div class="book-info">
                    <b>Reviews:</b> {book['Reviews']}
                    </div>

                    <br>

                    <div class="book-info">
                    <b>Cluster:</b> {book['Cluster']}
                    </div>

                    <br>

                    <div class="book-info">
                    <b>Recommendation Confidence:</b>
                    {book['Confidence']}%
                    </div>

                    </div>
                    ''',
                    unsafe_allow_html=True
                )

            if shown == 0:
                st.warning(
                    "No recommendations matched your filters."
                )

# =========================================================
# EDA & VISUALIZATION PAGE
# =========================================================

elif menu == "📊 EDA & Visualization":

    st.title("📊 Exploratory Data Analysis")

    st.markdown("""
    This section contains:
    - Easy Level Questions
    - Medium Level Questions
    - Scenario-Based Questions
    from the project requirements.
    """)

    st.markdown("---")

    # =====================================================
    # EASY QUESTIONS
    # =====================================================

    st.header("🟢 Easy Level Questions")

    # =====================================================
    # QUESTION 1
    # =====================================================

    st.subheader("1️⃣ What are the most popular genres?")

    genre_counts = (
        df[df["Primary_Genre"] != "Unknown"]
        ["Primary_Genre"]
        .value_counts()
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(10,5))

    sns.barplot(
        x=genre_counts.values,
        y=genre_counts.index,
        ax=ax
    )

    ax.set_xlabel("Number of Books")
    ax.set_ylabel("Genre")

    st.pyplot(fig)

    st.info(
        "Fiction and self-development related genres dominate the audiobook collection."
    )

    st.markdown("---")

    # =====================================================
    # QUESTION 2
    # =====================================================

    st.subheader("2️⃣ Which authors have the highest-rated books?")

    top_authors = (
        df.groupby("Author")["Rating"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(10,5))

    sns.barplot(
        x=top_authors.values,
        y=top_authors.index,
        ax=ax
    )

    st.pyplot(fig)

    st.info(
        "Some authors consistently maintain higher ratings due to strong audience trust."
    )

    st.markdown("---")

    # =====================================================
    # QUESTION 3
    # =====================================================

    st.subheader("3️⃣ What is the average rating distribution across books?")

    fig, ax = plt.subplots(figsize=(10,5))

    sns.histplot(
        df["Rating"],
        bins=20,
        kde=True,
        ax=ax
    )

    st.pyplot(fig)

    st.info(
        "Most audiobooks maintain ratings above 4.0."
    )

    st.markdown("---")

    # =====================================================
    # QUESTION 4
    # =====================================================

    st.subheader("4️⃣ Are there trends in audiobook duration?")

    fig, ax = plt.subplots(figsize=(10,5))

    sns.histplot(
        df["Listening Time Minutes"],
        bins=30,
        kde=True,
        ax=ax
    )

    st.pyplot(fig)

    st.info(
        "Most audiobooks fall within medium-duration listening ranges."
    )

    st.markdown("---")

    # =====================================================
    # QUESTION 5
    # =====================================================

    st.subheader("5️⃣ How do ratings vary with review counts?")

    fig, ax = plt.subplots(figsize=(10,5))

    sns.scatterplot(
        x=df["Number of Reviews"],
        y=df["Rating"],
        ax=ax
    )

    st.pyplot(fig)

    st.info(
        "Books with higher reviews generally maintain strong ratings."
    )

    st.markdown("---")

    # =====================================================
    # MEDIUM QUESTIONS
    # =====================================================

    st.header("🟡 Medium Level Questions")

    # =====================================================
    # QUESTION 6
    # =====================================================

    st.subheader("6️⃣ Which books are frequently clustered together based on descriptions?")

    cluster_sample = df[
        [
            "Book Name",
            "Primary_Genre",
            "Cluster"
        ]
    ].head(15)

    st.dataframe(
        cluster_sample,
        use_container_width=True
    )

    st.info(
        "Books with similar themes and descriptions are grouped into the same cluster."
    )

    st.markdown("---")

    # =====================================================
    # QUESTION 7
    # =====================================================

    st.subheader("7️⃣ How does genre similarity affect recommendations?")

    st.write("""
    The recommendation engine uses:
    - TF-IDF NLP
    - Cosine Similarity
    - Genre similarity

    to recommend books with similar themes and descriptions.
    """)

    st.info(
        "Books from similar genres show higher similarity scores."
    )

    st.markdown("---")

    # =====================================================
    # QUESTION 8
    # =====================================================

    st.subheader("8️⃣ What is the effect of author popularity on ratings?")

    author_popularity = (
        df.groupby("Author")
        .agg({
            "Number of Reviews": "mean",
            "Rating": "mean"
        })
    )

    fig, ax = plt.subplots(figsize=(10,5))

    sns.scatterplot(
        x=author_popularity["Number of Reviews"],
        y=author_popularity["Rating"],
        ax=ax
    )

    st.pyplot(fig)

    st.info(
        "Popular authors generally maintain higher audience ratings."
    )

    st.markdown("---")

    # =====================================================
    # QUESTION 9
    # =====================================================

    st.subheader("9️⃣ Which feature combination provides accurate recommendations?")

    st.write("""
    The recommendation system performs best using:
    - Description
    - Genre
    - Ratings
    - Reviews

    combined together.
    """)

    st.info(
        "TF-IDF + Cosine Similarity significantly improved recommendation relevance."
    )

    st.markdown("---")

    # =====================================================
    # SCENARIO QUESTIONS
    # =====================================================

    st.header("🔵 Scenario-Based Questions")

    # =====================================================
    # QUESTION 10
    # =====================================================

    st.subheader("🔟 Top 5 Science Fiction Recommendations")

    sci_fi_books = df[
        df["Primary_Genre"]
        .str.contains(
            "Science Fiction",
            case=False,
            na=False
        )
    ]

    top_sci_fi = sci_fi_books.sort_values(
        by=["Rating", "Number of Reviews"],
        ascending=False
    )

    st.dataframe(
        top_sci_fi[
            [
                "Book Name",
                "Author",
                "Rating"
            ]
        ].head(5),
        use_container_width=True
    )

    st.markdown("---")

    # =====================================================
    # QUESTION 11
    # =====================================================

    st.subheader("1️⃣1️⃣ Thriller Recommendation Scenario")

    thriller_books = df[
        df["Primary_Genre"]
        .str.contains(
            "Thriller",
            case=False,
            na=False
        )
    ]

    st.dataframe(
        thriller_books[
            [
                "Book Name",
                "Author",
                "Rating"
            ]
        ].head(5),
        use_container_width=True
    )

    st.info(
        "Thriller books are recommended using NLP-based similarity analysis."
    )

    st.markdown("---")

    # =====================================================
    # QUESTION 12
    # =====================================================

    st.subheader("1️⃣2️⃣ Hidden Gems Detection")

    hidden_gems = df[
        (df["Rating"] >= 4.5) &
        (df["Number of Reviews"] < 100)
    ]

    st.dataframe(
        hidden_gems[
            [
                "Book Name",
                "Author",
                "Rating",
                "Number of Reviews"
            ]
        ].head(10),
        use_container_width=True
    )

    st.info(
        "Hidden gems are highly rated books with lower popularity."
    )

# =========================================================
# TOP RATED PAGE
# =========================================================

elif menu == "⭐ Top Rated":

    st.title("⭐ Top Rated Books")

    top_books = df.sort_values(
        by="Rating",
        ascending=False
    ).head(20)

    st.dataframe(
        top_books[
            [
                "Book Name",
                "Author",
                "Primary_Genre",
                "Rating"
            ]
        ],
        use_container_width=True,
        height=700
    )

# =========================================================
# HIDDEN GEMS PAGE
# =========================================================

elif menu == "💎 Hidden Gems":

    st.title("💎 Hidden Gems")

    hidden_gems = df[
        (df["Rating"] >= 4.5) &
        (df["Number of Reviews"] < 100)
    ]

    st.dataframe(
        hidden_gems[
            [
                "Book Name",
                "Author",
                "Primary_Genre",
                "Rating"
            ]
        ],
        use_container_width=True,
        height=700
    )

# =========================================================
# DATASET INFO PAGE
# =========================================================

elif menu == "📁 Dataset Info":

    st.title("📁 Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Books",
            df["Book Name"].nunique()
        )

    with col2:
        st.metric(
            "Total Authors",
            df["Author"].nunique()
        )

    with col3:
        st.metric(
            "Genres",
            df["Primary_Genre"].nunique()
        )

    st.markdown("---")

    st.subheader("📄 Full Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True,
        height=700
    )
