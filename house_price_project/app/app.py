from flask import Flask, request, jsonify
import traceback
from src.predict import load_model, predict
app = Flask(__name__)
MODEL = None

@app.before_first_request
def load():
    global MODEL
    MODEL = load_model()

@app.route('/predict', methods=['POST'])
def predict_route():
    try:
        data = request.json
        # expect a single record JSON with keys matching training features
        pred = predict(MODEL, data)
        return jsonify({'prediction': float(pred[0])})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
