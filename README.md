# Book Recommendation System (Production-Ready)

This project transforms a notebook prototype into a modular, deployable ML system. It features a weighted TF-IDF engine, experiment tracking, and a containerized Flask API.

This is a production-oriented upgrade of an earlier prototype version.  
The original notebook-based implementation is available [here](https://github.com/HanaNassef/book-rec-system-prototype)

## Key Features

### 🔹 Weighted NLP Engine
- Uses TF-IDF with `ngram_range=(1, 2)`
- Applies custom genre weighting (**1.75x boost**)

### 🔹 Experiment Tracking
- Integrated with **Weights & Biases (W&B)**
- Tracks training runs and metrics

### 🔹 Evaluation Pipeline
- Automated **Precision@K** evaluation
- Achieved **0.95 Precision@10**

### 🔹 Production Architecture
- Fully Dockerized
- Clean separation of concerns



## Project Structure

```plaintext
├── data/           # Cleaned dataset (CSV)
├── src/
│   ├── train_model.py   # Cleans data and generates artifacts
│   ├── recommender.py   # Core inference logic
│   └── evaluate.py      # Evaluation script for Precision@K
├── templates/      # HTML Web Interface
├── app.py          # Flask API (entry point)
├── Dockerfile      # Container configuration
└── requirements.txt
```
## How to Run

### Option 1: (Docker)

The container will automatically train the model and start the server.

Build the image:
```bash
docker build -t book-recommender .
```
Run with W&B Tracking:
```bash
docker run -p 5000:5000 -e WANDB_API_KEY=your_key_here book-recommender
```
###  Option 2: Local Development

Install dependencies:
```bash
pip install -r requirements.txt
```
Set Path (Windows):
```bash
set PYTHONPATH=%cd%
```
Train & Evaluate:
```bash
python src/train_model.py
python src/evaluate.py
```
Launch App:
```bash
python app.py
```
Visit: http://localhost:5000

## Evaluation & Metrics

The system is evaluated using Precision@K, measuring how many of the top 10 recommendations share at least one genre with the input book.

Baseline Score: 0.95 @ K=10
Tracking: All metrics are logged to the book-rec-system project on W&B

