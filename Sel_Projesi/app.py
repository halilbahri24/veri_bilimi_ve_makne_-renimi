from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Kaydedilen model ve ön işleyiciyi yüklüyoruz
model = joblib.load("sel_modeli.joblib")
preprocessor = joblib.load("preprocessor.joblib")

@app.route("/tahmin", methods=["POST"])
def tahmin_et():
    # İstekten JSON verisini alıyoruz
    veri = request.get_json()
    
    # Tek satırlık DataFrame'e çevirip eğitimdeki sütun sırasını koruyoruz
    df_yeni = pd.DataFrame([veri])
    
    # Veriyi aynı ölçekleyici/kodlayıcı ile dönüştürüp tahmin yapıyoruz
    X_yeni = preprocessor.transform(df_yeni)
    tahmin = int(model.predict(X_yeni)[0])
    
    sonuc = "Yüksek Sel Riski (Sel Var)" if tahmin == 1 else "Düşük Sel Riski (Sel Yok)"
    
    return jsonify({
        "tahmin_kodu": tahmin,
        "sonuc": sonuc
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)