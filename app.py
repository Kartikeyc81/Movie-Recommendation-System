
import re
import textwrap
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="MovieVerse | Discover Movies",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #080d1b;
    color: #f5f5fa;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #10182b;
    border-right: 1px solid #202b45;
}

[data-testid="stSidebar"] * {
    color: #e4e7f0;
}

.brand {
    font-size: 30px;
    font-weight: 800;
    text-align: center;
    padding: 20px 0 5px;
    color: #ffffff;
}

.brand span {
    color: #9361ff;
}

.brand-subtitle {
    text-align: center;
    color: #9ba8c2;
    font-size: 13px;
    margin-bottom: 35px;
}

.sidebar-label {
    color: #8997b4;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin: 25px 0 12px;
}

.sidebar-info {
    background: #1b2741;
    border: 1px solid #293957;
    border-radius: 14px;
    padding: 16px;
    color: #b9c4da;
    font-size: 13px;
    line-height: 1.8;
}

.hero {
    background:
        radial-gradient(circle at 85% 20%, #49318a 0%, transparent 35%),
        linear-gradient(120deg, #182541, #11182d 65%, #24194b);
    border: 1px solid #39416d;
    border-radius: 22px;
    padding: 42px 35px;
    margin-top: 10px;
    margin-bottom: 30px;
}

.hero-tag {
    color: #b99aff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    font-weight: 800;
    margin: 15px 0;
}

.hero p {
    color: #c1c8dc;
    font-size: 16px;
}

.hero-highlight {
    color: #a77aff;
}

.section-heading {
    color: #ffffff;
    font-size: 23px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 18px;
}

.stTextInput input {
    background: #10182b !important;
    color: white !important;
    border: 1px solid #46527a !important;
    border-radius: 12px !important;
    padding: 14px !important;
}

.stTextInput input:focus {
    border-color: #9562ff !important;
    box-shadow: 0 0 0 1px #9562ff !important;
}

.stTextInput label {
    color: #c7cde0 !important;
}

.stFormSubmitButton button {
    background: linear-gradient(100deg, #7045e8, #4939d5);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 700;
    padding: 12px 20px;
    transition: 0.25s;
}

.stFormSubmitButton button:hover {
    background: linear-gradient(100deg, #8d65ff, #6254ed);
    border: none;
}

.movie-card {
    background: linear-gradient(145deg, #192640, #111a2e);
    border: 1px solid #2b3b5c;
    border-radius: 16px;
    padding: 18px;
    min-height: 190px;
    transition: 0.25s;
    margin-bottom: 15px;
    overflow-wrap: anywhere;
}

.movie-card:hover {
    border-color: #9361ff;
    transform: translateY(-5px);
    box-shadow: 0 10px 30px #00000055;
}

.movie-number {
    color: #a98aff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.movie-title {
    color: #ffffff;
    font-size: 18px;
    font-weight: 700;
    margin-top: 16px;
    margin-bottom: 12px;
}

.movie-genre {
    color: #aab6cf;
    font-size: 13px;
    min-height: 38px;
}

.movie-score {
    display: inline-block;
    background: #35236f;
    color: #d8c8ff;
    border-radius: 30px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 700;
    margin-top: 12px;
}

.tip-box {
    background: #171f39;
    border: 1px solid #383568;
    border-radius: 14px;
    padding: 17px;
    color: #d5d9e8;
    margin-top: 25px;
}

.footer {
    color: #75819c;
    text-align: center;
    font-size: 12px;
    padding: 30px 0 10px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. SIDEBAR
# ==================================================

with st.sidebar:

    st.html("""
        <div class="brand">
            Movie<span>Verse</span>
        </div>

        <div class="brand-subtitle">
            Find. Explore. Enjoy.
        </div>
    """)

    st.markdown("### 🎬 Discover")

    st.markdown("**⌂  Home**")
    st.markdown("**⌕  Movie Search**")
    st.markdown("**ⓘ  About**")

    st.divider()

    st.html("""
        <div class="sidebar-label">
            ABOUT THIS PROJECT
        </div>

        <div class="sidebar-info">
            A movie recommendation prototype powered by
            Machine Learning.

            <br><br>

            <b>Technologies</b><br>
            Python<br>
            Pandas<br>
            Scikit-learn<br>
            Streamlit
        </div>
    """)

    st.markdown("")

    st.caption("🎥 Built with Python and Machine Learning")


# ==================================================
# 4. LOAD MOVIE DATA
# ==================================================

DATA_PATH = Path(__file__).parent / "data" / "movies.csv"


@st.cache_data
def load_movies():

    movies = pd.read_csv(DATA_PATH)

    movies = movies.dropna(subset=["title"]).copy()

    movies["clean_title"] = movies["title"].apply(
        lambda title: re.sub(
            r"[^a-zA-Z0-9 ]",
            "",
            str(title)
        )
    )

    return movies


# ==================================================
# 5. CREATE TF-IDF MODEL
# ==================================================

@st.cache_resource
def create_model(clean_titles):

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2)
    )

    tfidf_matrix = vectorizer.fit_transform(
        clean_titles
    )

    return vectorizer, tfidf_matrix


# ==================================================
# 6. SEARCH FUNCTION
# ==================================================

def search_movies(title, movies, vectorizer, tfidf_matrix):

    clean_query = re.sub(
        r"[^a-zA-Z0-9 ]",
        "",
        title
    )

    query_vector = vectorizer.transform(
        [clean_query]
    )

    similarity_scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    top_indices = similarity_scores.argsort()[::-1][:5]

    results = movies.iloc[top_indices].copy()

    results["similarity"] = similarity_scores[top_indices]

    results = results[
        results["similarity"] > 0
    ]

    return results


# ==================================================
# 7. LOAD DATA AND MODEL
# ==================================================

try:

    movies = load_movies()

    vectorizer, tfidf_matrix = create_model(
        tuple(movies["clean_title"])
    )

except FileNotFoundError:

    st.error(
        "Could not find data/movies.csv. "
        "Please check your project folder."
    )

    st.stop()

except Exception as error:

    st.error(
        f"Something went wrong while loading the model: {error}"
    )

    st.stop()


# ==================================================
# 8. HERO SECTION
# ==================================================

hero_html = """
<div class="hero">

    <div class="hero-tag">
        YOUR PERSONAL MOVIE DISCOVERY EXPERIENCE
    </div>

    <h1>
        Discover Your Next<br>
        <span class="hero-highlight">Favourite Movie.</span>
    </h1>

    <p>
        Search for a movie title and discover similar movies
        using Machine Learning.
    </p>

</div>
"""

st.html(
    textwrap.dedent(hero_html).strip()
)


# ==================================================
# 9. SEARCH SECTION
# ==================================================

st.html("""
    <div class="section-heading">
        🔎 Find Similar Movies
    </div>
""")

with st.form("movie_search_form"):

    movie_title = st.text_input(
        "Movie title",
        placeholder="Try Toy Story, Batman, Inception..."
    )

    search_button = st.form_submit_button(
        "✦  Discover Movies",
        use_container_width=True
    )


# ==================================================
# 10. DISPLAY MOVIE RESULTS
# ==================================================

if search_button:

    if not movie_title.strip():

        st.warning(
            "Please enter a movie title."
        )

    else:

        results = search_movies(
            movie_title,
            movies,
            vectorizer,
            tfidf_matrix
        )

        if results.empty:

            st.warning(
                "No matching movie titles found. "
                "Try another movie title."
            )

        else:

            st.html(
                f"""
                <div class="section-heading">
                    ⭐ Top {len(results)} Matching Movies
                </div>
                """
            )

            columns = st.columns(5)

            for index, (_, movie) in enumerate(
                results.iterrows()
            ):

                with columns[index]:

                    genre = movie.get(
                        "genres",
                        "Genre unavailable"
                    )

                    if pd.isna(genre):
                        genre = "Genre unavailable"

                    title = str(movie["title"])

                    score = movie["similarity"] * 100

                    card_html = f"""
                    <div class="movie-card">

                        <div class="movie-number">
                            MOVIE {index + 1}
                        </div>

                        <div class="movie-title">
                            {title}
                        </div>

                        <div class="movie-genre">
                            {genre}
                        </div>

                        <div class="movie-score">
                            ✦ {score:.2f}% Match
                        </div>

                    </div>
                    """

                    st.html(
                        textwrap.dedent(card_html).strip()
                    )


# ==================================================
# 11. DISCOVERY TIP
# ==================================================

else:

    st.html("""
        <div class="tip-box">

            💡 <b>Discovery tip:</b>

            Search for a movie title to explore other
            titles with similar wording.

        </div>
    """)


# ==================================================
# 12. FOOTER
# ==================================================

st.html("""
    <div class="footer">

        MOVIEVERSE &nbsp; | &nbsp;

        Powered by Python, TF-IDF and Cosine Similarity

    </div>
""")
