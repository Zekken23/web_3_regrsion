from flask import Flask, render_template, request, send_file
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import io

app = Flask(__name__)

# Load Model Data
model_data = joblib.load('xgboost_regression_model.pkl')
model = model_data['model']
features = model_data['features']
encoders = model_data['encoders']

BATCH_RESULT_PATH = os.path.join('static', 'batch_result.csv')

def prepare_batch_features(df_batch):
    missing_features = [col for col in features if col not in df_batch.columns]
    if missing_features:
        raise ValueError("Kolom fitur tidak ditemukan: " + ", ".join(missing_features))

    df_model = df_batch[features].copy()
    cat_features = set(encoders.keys())

    for col in features:
        if col in cat_features:
            le = encoders[col]
            df_model[col] = df_model[col].fillna(le.classes_[0]).astype(str)
            df_model[col] = df_model[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
            df_model[col] = le.transform(df_model[col])
        else:
            df_model[col] = pd.to_numeric(df_model[col], errors='coerce').fillna(0.0)

    return df_model

def get_dashboard_data():
    # Load raw data
    df_raw = pd.read_csv('AgroFertilizerLoss.csv')
    raw_shape = df_raw.shape
    
    # Preprocessing (sesuai train_regression.py)
    y = df_raw['Fertilizer_Loss_Percentage']
    columns_to_drop = [
        'Total_Fertilizer_Loss_kg_ha',
        'Nitrogen_Loss',
        'Phosphorus_Loss',
        'Potassium_Loss',
        'Fertilizer_Loss_Percentage'
    ]
    X = df_raw.drop(columns=columns_to_drop)
    
    # Dropna
    X_clean = X.dropna()
    y_clean = y.loc[X_clean.index]
    clean_shape = (X_clean.shape[0], X_clean.shape[1] + 1) # +1 untuk target
    
    # Encode for metric calculation
    X_encoded = X_clean.copy()
    for col, le in encoders.items():
        # Handle unseen labels by assigning a default or standard transform
        X_encoded[col] = X_encoded[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
        X_encoded[col] = le.transform(X_encoded[col])
        
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y_clean, test_size=0.2, random_state=42)
    
    # Predict for metrics
    y_pred = model.predict(X_test)
    metrics = {
        'mae': round(mean_absolute_error(y_test, y_pred), 4),
        'mse': round(mean_squared_error(y_test, y_pred), 4),
        'r2': round(r2_score(y_test, y_pred), 4)
    }
    
    return {
        'raw_head': df_raw.head().to_html(classes="table table-striped table-hover", index=False),
        'raw_shape': raw_shape,
        'clean_head': pd.concat([X_clean, y_clean], axis=1).head().to_html(classes="table table-striped table-hover", index=False),
        'clean_shape': clean_shape,
        'train_shape': X_train.shape,
        'test_shape': X_test.shape,
        'metrics': metrics
    }

@app.route('/')
def dashboard():
    data = get_dashboard_data()
    return render_template('dashboard.html', data=data)

@app.route('/single_test', methods=['GET', 'POST'])
def single_test():
    prediction = None
    # Pisahkan fitur kategori dan numerik untuk form UI
    cat_features = list(encoders.keys())
    num_features = [f for f in features if f not in cat_features]
    
    if request.method == 'POST':
        input_data = {}
        # Ambil data dari form
        for f in features:
            val = request.form.get(f)
            # Konversi numerik jika perlu
            if f in num_features:
                input_data[f] = float(val) if val else 0.0
            else:
                input_data[f] = val
                
        df_input = pd.DataFrame([input_data])
        
        # Encoding input kategori
        for col, le in encoders.items():
            if col in df_input.columns:
                # Handle unseen labels
                df_input[col] = df_input[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                df_input[col] = le.transform(df_input[col])
                
        # Prediksi
        pred = model.predict(df_input[features])[0]
        prediction = round(pred, 4)
        
    return render_template('single_test.html', features=features, cat_features=cat_features, num_features=num_features, encoders=encoders, prediction=prediction)

@app.route('/batch_test', methods=['GET', 'POST'])
def batch_test():
    result_html = None
    error = None
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            error = "Pilih file CSV terlebih dahulu."
        elif not file.filename.lower().endswith('.csv'):
            error = "File harus berformat CSV."
        else:
            try:
                df_batch = pd.read_csv(file)
                df_display = df_batch.copy()
                df_model = prepare_batch_features(df_batch)

                df_display['Prediksi_Fertilizer_Loss_%'] = np.round(model.predict(df_model), 4)

                os.makedirs(os.path.dirname(BATCH_RESULT_PATH), exist_ok=True)
                df_display.to_csv(BATCH_RESULT_PATH, index=False)

                result_html = df_display.head(10).to_html(classes="table table-bordered table-sm", index=False)
            except Exception as exc:
                error = f"Gagal memproses file CSV: {exc}"

    return render_template('batch_test.html', result_html=result_html, error=error)

@app.route('/download')
def download():
    return send_file(BATCH_RESULT_PATH, as_attachment=True)

if __name__ == '__main__':
    app.run(port=5010, debug=True)
