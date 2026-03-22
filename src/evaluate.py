import pandas as pd
import numpy as np
import ast
import wandb
from src.recommender import BookRecommender

def calculate_metrics(k=10):
    wandb.init(project="book-rec-system", job_type="evaluation")
    
    rec_sys = BookRecommender()
    
    test_titles = ["The Water Walls", "Alexander's Infinity"] 
    
    precisions = []
    
    for title in test_titles:
        target_row = rec_sys.df[rec_sys.df['Book'] == title]
        if target_row.empty:
            print(f"Skipping '{title}': Not found in dataset.")
            continue
            
        recommendations = rec_sys.get_recommendations(title=title)
        if recommendations.empty:
            continue
            
        target_genres_raw = target_row['Genres'].iloc[0]
        target_genres = set(ast.literal_eval(target_genres_raw))
        
        hits = 0
        for _, row in recommendations.iterrows():
            rec_genres_raw = row['Genres']
            rec_genres = set(ast.literal_eval(rec_genres_raw)) if isinstance(rec_genres_raw, str) else set(rec_genres_raw)
            
            if target_genres.intersection(rec_genres):
                hits += 1
        
        precisions.append(hits / k)
        
    if precisions:
        mean_p = np.mean(precisions)
        print(f"Mean Precision@{k}: {mean_p:.2f}")
        
        wandb.log({f"precision_at_{k}": mean_p})
    else:
        print("No valid tests were run.")
    
    wandb.finish()

if __name__ == "__main__":
    calculate_metrics()