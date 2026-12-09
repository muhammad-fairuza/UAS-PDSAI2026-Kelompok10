"""Demo lokal: prediksi risiko kematian pasien gagal jantung.

Jalankan:  streamlit run app.py
Hanya untuk demonstrasi akademik, bukan alat diagnosis klinis.
"""
import streamlit as st
from model_engine import load_data, train_models, WINSOR_COLS

st.set_page_config(page_title='Demo SMOTE-ENN Gagal Jantung', page_icon='🫀', layout='centered')


@st.cache_resource
def get_models():
    df, limits = load_data()
    return train_models(df), limits


models, limits = get_models()

st.title('Prediksi Risiko Kematian Pasien Gagal Jantung')
st.caption('UAS PDSAI 2026 · Kelompok 10 · Muhammad Fairuza & Dwi Hamdan Sukran · Magister Kecerdasan Buatan, Universitas Syiah Kuala')
st.write('Bandingkan **Metode A** (Random Forest, Paper A) dan **Metode B** (SMOTE-ENN + Random Forest, Paper B) '
         'untuk satu pasien. Model dilatih pada 299 pasien dataset Heart Failure Clinical Records dengan 3 fitur.')

col1, col2 = st.columns(2)
with col1:
    sc = st.number_input('Serum creatinine (mg/dL)', min_value=0.3, max_value=10.0, value=1.3, step=0.1)
    ef = st.slider('Ejection fraction (%)', min_value=10, max_value=80, value=30)
with col2:
    sex = st.radio('Jenis kelamin', ['Laki-laki', 'Perempuan'], horizontal=True)
    threshold = st.slider('Ambang keputusan', 0.1, 0.9, 0.5, 0.05,
                          help='Probabilitas di atas ambang ini dianggap berisiko tinggi.')

# winsorization yang sama dengan data latih
x = [[min(sc, limits['serum_creatinine']), min(ef, limits['ejection_fraction']), 1 if sex == 'Laki-laki' else 0]]

st.divider()
cA, cB = st.columns(2)
for col, key, title in [(cA, 'A', 'Metode A: Random Forest'), (cB, 'B', 'Metode B: SMOTE-ENN + RF')]:
    p = float(models[key].predict_proba(x)[0])
    with col:
        st.subheader(title)
        st.metric('Probabilitas meninggal', f'{p:.0%}')
        st.progress(p)
        if p >= threshold:
            st.error('Risiko tinggi')
        else:
            st.success('Risiko rendah')

st.info('Hasil penelitian (100 split acak): Metode B menaikkan sensitivitas dari 0,52 menjadi 0,68, '
        'tetapi spesifisitas turun dari 0,81 menjadi 0,75. Metode B lebih cocok untuk skrining awal.')
st.caption('Demo akademik, bukan alat diagnosis. Keputusan klinis tetap pada tenaga medis.')
