from flask import Flask, jsonify, request, render_template
from src.recommender import BookRecommender  

app = Flask(__name__)

recommender = BookRecommender()

@app.route('/')
def home():
    return render_template('html.html')

@app.route('/recommendations', methods=['POST'])
def recommendations():
    data = request.get_json()

    try:
        recs_df = recommender.get_recommendations(
            title=data.get('title'),
            genres=data.get('genres'),
            excluded_authors=data.get('excluded_authors'),
            rating_range=data.get('rating_range')
        )
        
        return jsonify(recommendations=recs_df.to_dict(orient='records'))
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'POST'
    return response

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)