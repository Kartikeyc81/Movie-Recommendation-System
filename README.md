MOVIE RECOMMENDER

Try Here:
https://movie-recommendation-system-8udklfc9oyph8txzpgmkre.streamlit.app/

I have created a movie search and recommendation system (prototype) using Python – along with Pandas, NumPy and Scikit-learn.

The aim of this project is to create a tool which enables users to search for movies and then find other movies which are similar to those searched for (using NLP and similarity methods).

TF-IDF and Cosine Similarity are used to compare movies and find those most similar to a search query.

FEATURES

Search for movies (within a Jupyter Notebook).
Clean movie titles.

Convert movie titles to TF-IDF vectors.

Use Cosine Similarity to determine similarity between movies.
Find the top 5 most similar movies to a search query.
Show similarity values for movies along with details about them.

TECHNOLOGIES USED

Tools
Python
Pandas
NumPy
Scikit-learn (for TF-IDF and Cosine Similarity)
Jupyter Notebook
ipywidgets (for creating interactive search)
Project
```text
Movie-Recommendation-System/
│
├── data/
|      └── movies.csv
│   
│
├── notebooks/
│   └── movie_recommendation.ipynb
│
├── README.md
├── requirements.txt
└── .gitignore
```
HOW IT WORKS

1. Load data
Data relating to movies is loaded into Pandas DataFrames. Movie titles are then processed.
2. Convert to TF-IDF vectors
Movie titles are converted into numerical form using TF-IDF.
3. Determine similarity
Cosine Similarity is used to assess how similar movie titles are to a search query.
4. Find most similar movies
Similarity values are ordered (from highest to lowest) and the top 5 most similar movies are identified.
5. Search
Using ipywidgets, a search facility is added to Jupyter Notebooks. Users can type in movie names to search for movies – and see results as they do so.
Installation
1. Download code
```bash
git clone https://github.com/Kartikeyc81/Movie-Recommendation-System.git
```
2. Change directory to Project Folder
```bash
cd Movie-Recommendation-System
```
3. Set up Virtual Environment
```bash
python -m venv .venv
```
4. Start Virtual Environment
Windows:
```bash
.venv\Scripts\activate
```
5. Install packages
```bash
pip install -r requirements.txt
```
6. Start Jupyter Notebook
```bash
jupyter notebook
```
Launch Jupyter Notebook and open the notebook file in the notebooks sub-folder. Then run the notebook (by running each of its cells).

PROJECT

This is the first version of the system – for searching and finding movies similar to, a search query.

COMPLETED

Loaded data.
Processed data.
Converted movie titles to TF-IDF vectors.
Calculated similarity between movies using Cosine Similarity.
Identified top 5 most similar movies.
Provided interactive search functionality (within Jupyter Notebooks).

FUTURE IMPROVEMENTS

Add functionality to filter movies based on movie details (such as genre) – content based filtering.
Add functionality to filter movies based on user movie ratings – collaborative filtering.
Implement a combined approach to recommend movies to users.
Enhance movie search functionality and add more advanced movie title matching.
Evaluate recommendations.
Integrate with FastAPI (to provide back-end functionality).
Integrate with React (to provide front-end functionality).
Deploy the system.

SKILLS

As part of this project I am developing my skills in:

Python.
Pandas (for data handling).
Data processing – including use of NLP.
TF-IDF.
Similarity searches.
Interactive application creation.
Git and GitHub.

AUTHOR

Kartikey

This project was created (as both a self-learning and showcase project) to help develop my knowledge of Machine Learning and Recommendation Systems.
