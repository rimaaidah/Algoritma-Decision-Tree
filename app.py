from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import json

app = Flask(__name__)

# Muat model
model = joblib.load('model_plane.joblib')

# Muat dataset (pastikan nama file sama)
df = pd.read_csv("Airplane_Crashes_and_Fatalities_Since_1908.csv")

# Bersihkan data dasar untuk grafik
df['Date'] = df['Date'].astype(str)
df['Year'] = df['Date'].str[-4:].astype(float)
df = df.dropna(subset=['Year'])
grafik_data = df.groupby('Year').size().reset_index(name='Jumlah')

@app.route('/')
def home():
    # Ubah data grafik ke format JSON biar bisa dibaca Chart.js
    tahun = grafik_data['Year'].astype(int).tolist()
    jumlah = grafik_data['Jumlah'].tolist()
    return render_template('index.html', tahun=json.dumps(tahun), jumlah=json.dumps(jumlah))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        aboard = float(request.form['aboard'])
        fatalities = float(request.form['fatalities'])
        ground = float(request.form['ground'])
        year = float(request.form['year'])

        features = np.array([[aboard, fatalities, ground, year]])
        prediction = model.predict(features)[0]

        if prediction == 1:
            result = "Sebagian besar penumpang SELAMAT"
            color = "result-safe"
        else:
            result = "Mayoritas penumpang TIDAK SELAMAT"
            color = "result-danger"

        tahun = grafik_data['Year'].astype(int).tolist()
        jumlah = grafik_data['Jumlah'].tolist()

        return render_template('index.html', 
                               result=result, 
                               color=color,
                               aboard=aboard, fatalities=fatalities, ground=ground, year=year,
                               tahun=json.dumps(tahun), jumlah=json.dumps(jumlah))
    except Exception as e:
        return render_template('index.html', result=f"Terjadi kesalahan: {str(e)}")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
