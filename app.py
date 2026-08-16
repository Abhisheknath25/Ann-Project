import os
import sys
import io
import json
import warnings
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file

# Ensure UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import predict

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"success": False, "error": "No input payload provided"}), 400

        sepal_length = float(data.get('sepal_length', 5.1))
        sepal_width = float(data.get('sepal_width', 3.5))
        petal_length = float(data.get('petal_length', 1.4))
        petal_width = float(data.get('petal_width', 0.2))
        model_type = data.get('model_type', 'ann')

        result = predict.predict_single(
            sepal_length=sepal_length,
            sepal_width=sepal_width,
            petal_length=petal_length,
            petal_width=petal_width,
            model_type=model_type
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/predict-batch', methods=['POST'])
def api_predict_batch():
    try:
        model_type = request.form.get('model_type', 'ann')
        
        # Check if CSV file uploaded
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                return jsonify({"success": False, "error": "No file selected"}), 400
            
            df = pd.read_csv(file)
            result = predict.predict_batch(df, model_type=model_type)
            return jsonify(result)

        # Or JSON records in body
        data = request.get_json(silent=True)
        if data and 'records' in data:
            model_type = data.get('model_type', 'ann')
            df = pd.DataFrame(data['records'])
            result = predict.predict_batch(df, model_type=model_type)
            return jsonify(result)

        return jsonify({"success": False, "error": "No valid CSV file or records array provided"}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/model-info', methods=['GET'])
def api_model_info():
    try:
        meta = predict.get_model_meta()
        return jsonify({"success": True, "metadata": meta})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/sample-data', methods=['GET'])
def api_sample_data():
    samples = [
        {
            "id": "setosa_sample",
            "name": "Iris Setosa (Typical)",
            "species": "setosa",
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
            "description": "Short, narrow petals with wide sepals."
        },
        {
            "id": "versicolor_sample",
            "name": "Iris Versicolor (Typical)",
            "species": "versicolor",
            "sepal_length": 5.9,
            "sepal_width": 2.8,
            "petal_length": 4.2,
            "petal_width": 1.3,
            "description": "Balanced medium petals with characteristic venation."
        },
        {
            "id": "virginica_sample",
            "name": "Iris Virginica (Typical)",
            "species": "virginica",
            "sepal_length": 6.5,
            "sepal_width": 3.0,
            "petal_length": 5.5,
            "petal_width": 2.0,
            "description": "Long, broad petals and grand purple blossoms."
        },
        {
            "id": "boundary_sample",
            "name": "Borderline Sample (Versicolor/Virginica)",
            "species": "borderline",
            "sepal_length": 6.0,
            "sepal_width": 3.0,
            "petal_length": 4.8,
            "petal_width": 1.7,
            "description": "Morphology on the decision boundary between Versicolor and Virginica."
        }
    ]
    return jsonify({"success": True, "samples": samples})

@app.route('/api/download-template-csv', methods=['GET'])
def download_template():
    csv_content = "sepal_length,sepal_width,petal_length,petal_width\n5.1,3.5,1.4,0.2\n4.9,3.0,1.4,0.2\n6.0,2.2,4.0,1.0\n6.4,3.2,4.5,1.5\n6.3,3.3,6.0,2.5\n7.2,3.6,6.1,2.5\n"
    buffer = io.BytesIO()
    buffer.write(csv_content.encode('utf-8'))
    buffer.seek(0)
    return send_file(
        buffer,
        mimetype="text/csv",
        as_attachment=True,
        download_name="iris_batch_sample.csv"
    )

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("\n" + "=" * 60)
    print(f"🌸 Starting Iris AI Neural Network Web Service on http://0.0.0.0:{port} 🌸")
    print("=" * 60 + "\n")
    app.run(host='0.0.0.0', port=port, debug=False)
