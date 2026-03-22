import pandas as pd
import numpy as np
import pickle
from fuzzywuzzy import process

class BookRecommender:
    def __init__(self):
        # Load the pre-computed artifacts
        self.df = pd.read_csv("data/cleaned_dataset.csv")
        self.cosine_sim = np.load('models/cosine_sim.npy')
        with open('models/tfidf_model.pkl', 'rb') as f:
            self.tfidf = pickle.load(f)

    def get_recommendations(self, title=None, genres=None, excluded_authors=None, rating_range=None):
        if excluded_authors is None:
            excluded_authors = []
        if genres is None:
            genres = []

        recommended_books = pd.DataFrame()

        if title:
            # Title-based logic using pre-computed cosine_sim
            book_titles = self.df['Book'].tolist()
            match = process.extractOne(title, book_titles)
            
            if match and match[1] > 80:
                matched_title = match[0]
                idx = self.df[self.df['Book'] == matched_title].index[0]
                
                sim_scores = list(enumerate(self.cosine_sim[idx]))
                sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
                sim_scores = sim_scores[1:]  # Exclude the book itself
                
                book_indices = [i[0] for i in sim_scores]
                recommended_books = self.df.iloc[book_indices].copy()
                recommended_books['Similarity_Score'] = [sim_scores[i][1] for i in range(len(recommended_books))]
            else:
                return pd.DataFrame() # Return empty DF if no match

        else:
            # Filter-based logic
            if not genres and not rating_range:
                return pd.DataFrame()
            recommended_books = self.df.copy()

        # Apply Filters
        if excluded_authors:
            all_authors = self.df['Author'].unique().tolist()
            matched_excluded = {process.extractOne(a, all_authors)[0] for a in excluded_authors if process.extractOne(a, all_authors)[1] > 80}
            recommended_books = recommended_books[~recommended_books['Author'].isin(matched_excluded)]

        if genres:
            lowercase_genres = [g.lower() for g in genres]
            recommended_books = recommended_books[recommended_books['Genres'].apply(
                lambda x: any(g in str(x).lower() for g in lowercase_genres)
            )]
            
        if rating_range and len(rating_range) == 2:
            recommended_books = recommended_books[
                (recommended_books['Avg_Rating'] >= rating_range[0]) & 
                (recommended_books['Avg_Rating'] <= rating_range[1])
            ]
            
        # Final Sorting
        sort_col = 'Similarity_Score' if title else 'Avg_Rating'
        return recommended_books.head(10)[['Book', 'Author', 'Avg_Rating', 'URL', 'Genres']]