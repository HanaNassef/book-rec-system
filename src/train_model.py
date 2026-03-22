import pandas as pd
import wandb
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def train():
    wandb.init(project="book-rec-system", name="tfidf-weighted-ngrams")

    wandb.config.update({
        "vectorizer": "tfidf",
        "ngram_range": (1, 2),  
        "genre_weight": 1.75,      
        "stop_words": "english"
    })
    
    df = pd.read_csv("data/cleaned_dataset.csv")
    
    df['Genres'] = df['Genres'].fillna('')
    df['Description'] = df['Description'].fillna('')
    weighted_genres = (df['Genres'].astype(str) + ' ') * 3

    df['features'] = weighted_genres + df['Description'].astype(str)
    df['features'] = df['features'].fillna('')
  
    tfidf = TfidfVectorizer(
        stop_words='english', 
        ngram_range=(1, 2), 
        max_features=10000 
    )
    
    tfidf_matrix = tfidf.fit_transform(df['features']) 
    
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    with open('models/tfidf_model.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    
    np.save('models/cosine_sim.npy', cosine_sim)
    print("Model artifacts saved to /models")
    wandb.save('models/tfidf_model.pkl') 
    wandb.finish() 

    print("Model artifacts saved and uploaded to W&B!")

if __name__ == "__main__":
    train()