import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import tensorflow as tf

# Pastikan halaman diset terlebih dahulu untuk estetika dashboard
st.set_page_config(
    page_title="UrbanResilience Analytics Dashboard",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- STYLE CSS PREMIUM (MODERN DESIGN & HIGH CONTRAST) ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.main-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #1e3a8a, #2563eb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 5px;
    padding-bottom: 0px;
}
.tagline {
    font-size: 1.15rem;
    font-weight: 400;
    color: #475569;
    margin-top: 0px;
    margin-bottom: 25px;
    line-height: 1.6;
}
.premium-card {
    background: #ffffff;
    border-radius: 12px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05), 0 0 0 1px rgba(0, 0, 0, 0.02);
    border: 1px solid #e2e8f0;
    padding: 24px;
    margin-bottom: 22px;
}
.card-header {
    font-size: 1.3rem;
    font-weight: 600;
    color: #0f172a;
    margin-bottom: 10px;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 8px;
}
.card-body {
    color: #334155;
    font-size: 0.95rem;
    line-height: 1.6;
}
.bio-name {
    font-weight: 600;
    color: #2563eb;
}
.bio-details {
    color: #334155;
    font-size: 0.9rem;
    line-height: 1.6;
}
/* Penyelarasan menu samping (sidebar) dengan kontras tinggi */
[data-testid="stSidebar"] p, 
[data-testid="stSidebar"] span, 
[data-testid="stSidebar"] label, 
[data-testid="stSidebar"] li {
    color: #0f172a !important;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# --- DIREKTORI PENCARIAN MODEL OTOMATIS ---
possible_dirs = [
    "./",                                 
    "./project 1/",
    "./project 2/",
    "../",                                
    "../project 1/",
    "../project 2/",
    "../UAS DAMIN/",                      
    "../UAS DAMIN/project 1/",
    "../UAS DAMIN/project 2/",
    "../../UAS DAMIN/",                   
    "../../UAS DAMIN/project 1/",
    "../../UAS DAMIN/project 2/",
    "c:/Users/ASUS/Documents/Semester 6/UAS DAMIN/",
    "c:/Users/ASUS/Documents/Semester 6/UAS DAMIN/project 1/",
    "c:/Users/ASUS/Documents/Semester 6/UAS DAMIN/project 2/"
]

def find_file(filename):
    for d in possible_dirs:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    return None

# --- FUNGSI MEMUAT MODEL (DENGAN CACHE RESOURCE) ---
@st.cache_resource
def load_accident_objects(model_path, scaler_path, encoders_path):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    with open(encoders_path, 'rb') as f:
        encoders = pickle.load(f)
    return model, scaler, encoders

@st.cache_resource
def load_pollution_objects(model_path, scaler_path):
    model = tf.keras.models.load_model(model_path)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

# --- SIDEBAR MENU ---
st.sidebar.markdown("<h2 style='text-align: center; color: #3b82f6;'>Urban Resilience</h2>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "🏠 Halaman Utama & Kelompok",
        "🚗 Prediksi Keparahan Kecelakaan (US)",
        "🌬️ Peramalan Polusi Udara (China)"
    ]
)

# --- HALAMAN 1: HALAMAN UTAMA & KELOMPOK ---
if page == "🏠 Halaman Utama & Kelompok":
    st.markdown("<h1 class='main-title'>UrbanResilience Analytics Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p class='tagline'>Sistem Komputasi Terpadu untuk Mitigasi Risiko Keselamatan Transportasi dan Kesehatan Lingkungan Perkotaan Global.</p>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class='premium-card'>
        <div class='card-header'>Deskripsi Platform Analitis</div>
        <div class='card-body'>
            Platform ini berfungsi untuk menganalisis dan memproyeksikan dua indikator makro perkotaan global guna meningkatkan ketahanan kota (Urban Resilience):
            <ul>
                <li><b>Mitigasi Guncangan Mendadak (Acute Shocks Mitigation)</b>: Menggunakan model komputasi LightGBM untuk mengklasifikasikan tingkat keparahan risiko kecelakaan lalu lintas di AS berdasarkan parameter lingkungan dan spasial (Project 1).</li>
                <li><b>Proyeksi Tekanan Kronis (Chronic Stresses Projection)</b>: Menggunakan pemodelan numerik runtun waktu Stacked LSTM untuk meramal fluktuasi konsentrasi polutan udara PM2.5 di Tiongkok berdasarkan data historis (Project 2).</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        <div class='premium-card'>
            <div class='card-header'>Identitas Kelompok & Mahasiswa</div>
            <div class='card-body'>
                <b>Program Studi / Mata Kuliah</b>: Data Mining<br>
                <b>Semester</b>: 6 (UAS)<br><br>
                <div style='margin-bottom: 12px;'>
                    <span class='bio-name'>Mahasiswa 1:</span><br>
                    <span class='bio-details'>Nama: Khanin Oktavia<br>NIM: 2313020019</span>
                </div>
                <div style='margin-bottom: 12px;'>
                    <span class='bio-name'>Mahasiswa 2:</span><br>
                    <span class='bio-details'>Nama: Endrina Kya Almariva<br>NIM: 2313020035</span>
                </div>
                <div style='margin-bottom: 12px;'>
                    <span class='bio-name'>Mahasiswa 3:</span><br>
                    <span class='bio-details'>Nama: Helda Rizky Ramadhani<br>NIM: 2313020044</span>
                </div>
                <div>
                    <span class='bio-name'>Kelas:</span><br>
                    <span class='bio-details'>3 - A</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        # Menampilkan foto kelompok
        foto_path = find_file("foto_kelompok.jpg")
        if foto_path:
            st.image(foto_path, caption="Foto Wajah Anggota Kelompok UAS", use_container_width=True)
        else:
            # Jika foto kelompok tidak ada, coba cari di folder saat ini
            if os.path.exists("foto_kelompok.jpg"):
                st.image("foto_kelompok.jpg", caption="Foto Wajah Anggota Kelompok UAS", use_container_width=True)
            else:
                st.info("Catatan: Silakan letakkan file foto wajah Anda bernama 'foto_kelompok.jpg' di direktori proyek ini untuk memenuhi persyaratan UAS.")

# --- HALAMAN 2: PREDIKSI KEPARAHAN KECELAKAAN (US) ---
elif page == "🚗 Prediksi Keparahan Kecelakaan (US)":
    st.markdown("<h1 class='main-title'>Mitigasi Guncangan Mendadak (Acute Shocks)</h1>", unsafe_allow_html=True)
    st.markdown("<p class='tagline'>Klasifikasi Tingkat Keparahan Risiko Kecelakaan Lalu Lintas Amerika Serikat</p>", unsafe_allow_html=True)
    
    # 2.1 Cari file model secara otomatis
    model_file = find_file("lgb_classifier.pkl")
    scaler_file = find_file("scaler.pkl")
    encoders_file = find_file("label_encoders.pkl")
    
    st.sidebar.subheader("Pengaturan Berkas Model")
    
    # Memuat berkas model
    lgb_model, accident_scaler, label_encoders = None, None, None
    
    if model_file and scaler_file and encoders_file:
        st.sidebar.success("Berkas model terdeteksi secara otomatis di sistem file.")
        auto_load = st.sidebar.checkbox("Muat otomatis berkas lokal", value=True)
        if auto_load:
            try:
                lgb_model, accident_scaler, label_encoders = load_accident_objects(model_file, scaler_file, encoders_file)
            except Exception as e:
                st.sidebar.error(f"Gagal memuat otomatis: {str(e)}")
    
    if lgb_model is None:
        st.info("Harap unggah berkas model dan preprocessing di bawah ini untuk memulai analisis:")
        up_model = st.file_uploader("Unggah lgb_classifier.pkl", type="pkl")
        up_scaler = st.file_uploader("Unggah scaler.pkl", type="pkl")
        up_encoders = st.file_uploader("Unggah label_encoders.pkl", type="pkl")
        
        if up_model and up_scaler and up_encoders:
            try:
                lgb_model = pickle.load(up_model)
                accident_scaler = pickle.load(up_scaler)
                label_encoders = pickle.load(up_encoders)
                st.success("Berkas berhasil diunggah dan dimuat!")
            except Exception as e:
                st.error(f"Gagal memuat berkas yang diunggah: {str(e)}")
                
    if lgb_model is not None and accident_scaler is not None and label_encoders is not None:
        st.markdown("### Masukkan Parameter Lingkungan & Spasial")
        
        # Ambil list kelas unik untuk selectbox dari LabelEncoder
        try:
            cities = sorted(list(label_encoders['City'].classes_))
            weather_conditions = sorted(list(label_encoders['Weather_Condition'].classes_))
            wind_directions = sorted(list(label_encoders['Wind_Direction'].classes_))
        except Exception as e:
            # Fallback jika gagal membaca class list
            cities = ["New York", "Los Angeles", "Chicago", "Unknown"]
            weather_conditions = ["Clear", "Cloudy", "Rain", "Snow", "Unknown"]
            wind_directions = ["CALM", "North", "South", "East", "West", "Unknown"]
            
        form_col1, form_col2 = st.columns(2)
        
        with form_col1:
            st.markdown("##### Fitur Numerik")
            distance = st.number_input("Jarak Kecelakaan / Distance (mi)", min_value=0.0, max_value=100.0, value=0.1, step=0.01)
            temp = st.slider("Suhu / Temperature (F)", min_value=-40.0, max_value=130.0, value=65.0)
            humidity = st.slider("Kelembapan / Humidity (%)", min_value=0.0, max_value=100.0, value=60.0)
            pressure = st.number_input("Tekanan Udara / Pressure (in)", min_value=20.0, max_value=40.0, value=29.9, step=0.1)
            visibility = st.slider("Jarak Pandang / Visibility (mi)", min_value=0.0, max_value=50.0, value=10.0)
            wind_speed = st.slider("Kecepatan Angin / Wind Speed (mph)", min_value=0.0, max_value=150.0, value=5.0)
            precipitation = st.number_input("Curah Hujan / Precipitation (in)", min_value=0.0, max_value=10.0, value=0.0, step=0.01)
            
            st.markdown("##### Fitur Spasial & Cuaca (Kategorikal)")
            city = st.selectbox("Kota / City", cities, index=cities.index("Unknown") if "Unknown" in cities else 0)
            weather = st.selectbox("Kondisi Cuaca / Weather Condition", weather_conditions, index=weather_conditions.index("Unknown") if "Unknown" in weather_conditions else 0)
            wind_dir = st.selectbox("Arah Angin / Wind Direction", wind_directions, index=wind_directions.index("Unknown") if "Unknown" in wind_directions else 0)

        with form_col2:
            st.markdown("##### Elemen Jalan & Lalu Lintas (Boolean)")
            amenity = st.checkbox("Amenity (Fasilitas Umum Terdekat)")
            crossing = st.checkbox("Crossing (Penyeberangan Jalan)")
            give_way = st.checkbox("Give Way (Rambu Beri Jalan)")
            junction = st.checkbox("Junction (Persimpangan)")
            no_exit = st.checkbox("No Exit (Jalan Buntu)")
            railway = st.checkbox("Railway (Rel Kereta)")
            station = st.checkbox("Station (Stasiun/Halte)")
            stop = st.checkbox("Stop Sign (Rambu Stop)")
            traffic_signal = st.checkbox("Traffic Signal (Lampu Lalu Lintas)")
            
            st.markdown("""
            <div class='premium-card' style='margin-top: 25px;'>
                <div class='card-header'>Informasi Tingkat Keparahan (Severity)</div>
                <div class='card-body'>
                    Model klasifikasi akan memproyeksikan risiko tingkat keparahan kecelakaan menjadi salah satu dari skala berikut:
                    <ul>
                        <li><b>Kelas 1</b>: Keparahan Sangat Ringan (Dampak minimal pada lalu lintas)</li>
                        <li><b>Kelas 2</b>: Keparahan Sedang (Penutupan lajur jangka pendek)</li>
                        <li><b>Kelas 3</b>: Keparahan Tinggi (Kemacetan signifikan)</li>
                        <li><b>Kelas 4</b>: Keparahan Sangat Tinggi (Penutupan total jalan utama)</li>
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("Hitung Estimasi Keparahan", use_container_width=True):
                # 2.2 Prapemrosesan Input
                try:
                    # Encode categorical inputs
                    city_encoded = label_encoders['City'].transform([city])[0] if city in label_encoders['City'].classes_ else label_encoders['City'].transform(['Unknown'])[0]
                    weather_encoded = label_encoders['Weather_Condition'].transform([weather])[0] if weather in label_encoders['Weather_Condition'].classes_ else label_encoders['Weather_Condition'].transform(['Unknown'])[0]
                    wind_dir_encoded = label_encoders['Wind_Direction'].transform([wind_dir])[0] if wind_dir in label_encoders['Wind_Direction'].classes_ else label_encoders['Wind_Direction'].transform(['Unknown'])[0]
                except Exception:
                    # Fallback jika encoding bermasalah
                    city_encoded = 0
                    weather_encoded = 0
                    wind_dir_encoded = 0
                
                # Log Transformation pada Distance
                dist_log = np.log1p(distance)
                
                # Scale numeric features
                # Urutan sesuai fit: ['Distance(mi)', 'Temperature(F)', 'Humidity(%)', 'Pressure(in)', 'Visibility(mi)', 'Wind_Speed(mph)', 'Precipitation(in)']
                raw_nums = np.array([[dist_log, temp, humidity, pressure, visibility, wind_speed, precipitation]])
                scaled_nums = accident_scaler.transform(raw_nums)[0]
                
                # Buat dictionary input
                input_data = {
                    'Distance(mi)': scaled_nums[0],
                    'Temperature(F)': scaled_nums[1],
                    'Humidity(%)': scaled_nums[2],
                    'Pressure(in)': scaled_nums[3],
                    'Visibility(mi)': scaled_nums[4],
                    'Wind_Speed(mph)': scaled_nums[5],
                    'Precipitation(in)': scaled_nums[6],
                    'City': city_encoded,
                    'Weather_Condition': weather_encoded,
                    'Wind_Direction': wind_dir_encoded,
                    'Amenity': int(amenity),
                    'Crossing': int(crossing),
                    'Give_Way': int(give_way),
                    'Junction': int(junction),
                    'No_Exit': int(no_exit),
                    'Railway': int(railway),
                    'Station': int(station),
                    'Stop': int(stop),
                    'Traffic_Signal': int(traffic_signal)
                }
                
                # Konversi ke DataFrame
                input_df = pd.DataFrame([input_data])
                
                # Cast tipe category
                for col in ['City', 'Weather_Condition', 'Wind_Direction']:
                    input_df[col] = input_df[col].astype('category')
                
                # Sesuaikan urutan kolom sesuai dengan training model
                try:
                    input_df = input_df[lgb_model.feature_name_]
                    
                    # Prediksi
                    pred_mapped = lgb_model.predict(input_df)[0]
                    pred_orig = pred_mapped + 1  # 0,1,2,3 -> 1,2,3,4
                    
                    # Tampilkan hasil
                    colors = {1: "#10b981", 2: "#3b82f6", 3: "#f59e0b", 4: "#ef4444"}
                    bg_colors = {1: "rgba(16, 185, 129, 0.15)", 2: "rgba(59, 130, 246, 0.15)", 3: "rgba(245, 158, 11, 0.15)", 4: "rgba(239, 68, 68, 0.15)"}
                    
                    st.markdown(f"""
                    <div style='background-color: {bg_colors[pred_orig]}; border: 1.5px solid {colors[pred_orig]}; border-radius: 12px; padding: 25px; text-align: center; margin-top: 20px;'>
                        <h3 style='color: {colors[pred_orig]}; margin-top: 0px;'>Hasil Prediksi Keparahan Kecelakaan</h3>
                        <p style='font-size: 3.5rem; font-weight: 800; color: {colors[pred_orig]}; margin: 10px 0;'>Kelas {pred_orig}</p>
                        <p style='color: #334155; font-size: 1.05rem; font-weight: 600; margin-bottom: 0px;'>
                            Risiko Keparahan: {("Sangat Ringan" if pred_orig==1 else "Sedang" if pred_orig==2 else "Tinggi" if pred_orig==3 else "Sangat Tinggi")}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Gagal menjalankan pemodelan komputasi: {str(e)}")
    else:
        st.warning("Silakan muat berkas model lgb_classifier.pkl, scaler.pkl, dan label_encoders.pkl terlebih dahulu.")

# --- HALAMAN 3: PERAMALAN POLUSI UDARA (CHINA) ---
elif page == "🌬️ Peramalan Polusi Udara (China)":
    st.markdown("<h1 class='main-title'>Proyeksi Tekanan Kronis (Chronic Stresses)</h1>", unsafe_allow_html=True)
    st.markdown("<p class='tagline'>Peramalan Konsentrasi Polutan PM2.5 di Tiongkok menggunakan Stacked LSTM</p>", unsafe_allow_html=True)
    
    # 3.1 Cari file model secara otomatis
    model_file = find_file("lstm_pollution_model.keras")
    scaler_file = find_file("scaler_pollution.pkl")
    
    st.sidebar.subheader("Pengaturan Berkas Model LSTM")
    
    lstm_model, pollution_scaler = None, None
    
    if model_file and scaler_file:
        st.sidebar.success("Berkas model LSTM terdeteksi otomatis.")
        auto_load = st.sidebar.checkbox("Muat otomatis berkas lokal", value=True)
        if auto_load:
            try:
                lstm_model, pollution_scaler = load_pollution_objects(model_file, scaler_file)
            except Exception as e:
                st.sidebar.error(f"Gagal memuat otomatis: {str(e)}")
                
    if lstm_model is None:
        st.info("Harap unggah berkas model Keras dan scaler di bawah ini untuk memulai peramalan:")
        up_model = st.file_uploader("Unggah lstm_pollution_model.keras", type=["keras", "h5"])
        up_scaler = st.file_uploader("Unggah scaler_pollution.pkl", type="pkl")
        
        if up_model and up_scaler:
            try:
                # Simpan file keras yang diunggah sementara untuk dibaca oleh tf.keras.models.load_model
                with open("temp_model.keras", "wb") as f:
                    f.write(up_model.getbuffer())
                lstm_model = tf.keras.models.load_model("temp_model.keras")
                pollution_scaler = pickle.load(up_scaler)
                st.success("Berkas berhasil dimuat!")
            except Exception as e:
                st.error(f"Gagal memuat berkas: {str(e)}")
                
    if lstm_model is not None and pollution_scaler is not None:
        # Nilai sampel awal PM2.5 yang realistis (30 langkah historis)
        default_values = [
            94.4, 98.2, 102.5, 88.0, 76.2, 81.4, 90.1, 95.3, 110.2, 120.5,
            105.0, 92.1, 85.4, 78.9, 72.1, 68.4, 75.3, 83.1, 91.0, 96.5,
            102.1, 108.4, 115.2, 122.0, 118.5, 112.1, 105.4, 99.1, 93.0, 88.5
        ]
        
        # Inisialisasi session state untuk menampung data runtun waktu jika belum ada
        if "pm25_values" not in st.session_state:
            st.session_state.pm25_values = default_values.copy()
            
        if "trigger_projection" not in st.session_state:
            st.session_state.trigger_projection = False

        st.markdown("### Penginputan Data Deret Waktu Historis (30 Jam Sebelumnya)")
        
        # 1. Input manual di bagian atas
        st.markdown("##### 📝 Input Teks Cepat (Pemisah Koma)")
        st.write("Masukkan 30 nilai konsentrasi PM2.5 (ug/m3) dipisahkan koma untuk mengisi tabel di bawah secara otomatis:")
        
        # Sediakan teks default dari session state saat ini
        current_text = ", ".join(map(str, st.session_state.pm25_values))
        quick_input = st.text_area("Deret Data PM2.5", value=current_text, height=80, label_visibility="collapsed")
        
        with st.expander("💡 Contoh Input Data (Bisa Di-copy)"):
            st.markdown("""
            **Pola Polusi Rendah (Sehat):**
            ```text
            15.2, 14.8, 16.0, 15.5, 14.2, 13.9, 15.1, 16.5, 17.0, 18.2, 17.5, 16.1, 15.4, 14.9, 14.1, 13.4, 14.3, 15.1, 16.0, 16.5, 17.1, 17.4, 18.2, 19.0, 18.5, 17.1, 16.4, 15.1, 14.0, 13.5
            ```
            
            **Pola Polusi Tinggi (Ekstrem/Tidak Sehat):**
            ```text
            180.4, 192.1, 210.5, 225.0, 240.2, 255.4, 260.1, 275.3, 290.2, 310.5, 295.0, 280.1, 265.4, 250.9, 235.1, 220.4, 215.3, 223.1, 241.0, 256.5, 272.1, 288.4, 305.2, 320.0, 310.5, 292.1, 275.4, 259.1, 243.0, 228.5
            ```
            
            **Pola Fluktuatif (Bawaan):**
            ```text
            94.4, 98.2, 102.5, 88.0, 76.2, 81.4, 90.1, 95.3, 110.2, 120.5, 105.0, 92.1, 85.4, 78.9, 72.1, 68.4, 75.3, 83.1, 91.0, 96.5, 102.1, 108.4, 115.2, 122.0, 118.5, 112.1, 105.4, 99.1, 93.0, 88.5
            ```
            """)
        
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("Terapkan ke Tabel & Jalankan Proyeksi", use_container_width=True):
                try:
                    parsed_values = [float(x.strip()) for x in quick_input.split(",") if x.strip() != ""]
                    if len(parsed_values) == 30:
                        st.session_state.pm25_values = parsed_values
                        st.session_state.trigger_projection = True
                        if hasattr(st, "rerun"):
                            st.rerun()
                        else:
                            st.experimental_rerun()
                    else:
                        st.error(f"Jumlah data tidak sesuai! Harap masukkan tepat 30 nilai. (Terdeteksi: {len(parsed_values)} nilai)")
                except ValueError:
                    st.error("Format salah! Pastikan hanya memasukkan angka yang dipisahkan koma.")
                    
        with col_btn2:
            if st.button("Reset ke Data Default", use_container_width=True):
                st.session_state.pm25_values = default_values.copy()
                st.session_state.trigger_projection = False
                if hasattr(st, "rerun"):
                    st.rerun()
                else:
                    st.experimental_rerun()
                    
        st.markdown("---")
        
        # 2. Tabel Interaktif di bawahnya
        st.markdown("##### 📊 Tabel Interaktif (Dapat Diedit Langsung)")
        st.write("Nilai pada tabel di bawah ini terisi otomatis dari input di atas. Anda juga dapat mengeklik sel secara langsung untuk mengedit nilainya secara detail:")
        
        df_input = pd.DataFrame({
            'Langkah Waktu': [f"Jam ke-{i+1}" for i in range(30)],
            'Konsentrasi PM2.5 (ug/m3)': st.session_state.pm25_values
        })
        
        # Data editor untuk pengeditan mudah
        edited_df = st.data_editor(df_input, num_rows="fixed", use_container_width=True, key="pm25_data_editor")
        input_values = edited_df['Konsentrasi PM2.5 (ug/m3)'].values
        
        run_projection = st.button("Jalankan Proyeksi Peramalan", use_container_width=True)
        
        if run_projection or st.session_state.trigger_projection:
            # Reset flag trigger agar tidak berjalan terus-menerus pada interaksi lain
            st.session_state.trigger_projection = False
            
            try:
                # Normalisasi data input
                scaled_input = pollution_scaler.transform(input_values.reshape(-1, 1))
                
                # Reshape ke tensor 3 dimensi [samples, timesteps, features] -> [1, 30, 1]
                X_input = scaled_input.reshape(1, 30, 1)
                
                # Lakukan peramalan
                pred_scaled = lstm_model.predict(X_input, verbose=0)
                pred_orig = pollution_scaler.inverse_transform(pred_scaled)[0, 0]
                
                st.markdown(f"""
                <div style='background-color: rgba(37, 99, 235, 0.08); border: 1.5px solid #2563eb; border-radius: 12px; padding: 20px; text-align: center; margin-top: 15px; margin-bottom: 25px;'>
                    <h4 style='color: #0f172a; margin-top: 0px;'>Hasil Proyeksi Fluktuasi PM2.5</h4>
                    <p style='font-size: 2.8rem; font-weight: 800; color: #2563eb; margin: 5px 0;'>{pred_orig:.4f} ug/m3</p>
                    <p style='color: #475569; font-size: 0.95rem;'>Konsentrasi PM2.5 terproyeksi pada Jam ke-31</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Membuat visualisasi grafik garis menggunakan Matplotlib
                fig, ax = plt.subplots(figsize=(12, 5))
                
                # Plot data historis
                ax.plot(range(1, 31), input_values, label='Konsentrasi Aktual (30 Jam)', color='#3b82f6', marker='o', markersize=4, linewidth=2)
                
                # Plot proyeksi/peramalan
                ax.plot([30, 31], [input_values[-1], pred_orig], color='#f59e0b', linestyle='--', marker='o', markersize=6, label='Hasil Proyeksi Jam ke-31')
                ax.scatter(31, pred_orig, color='#ef4444', s=100, zorder=5)
                
                # Set label & estetika chart
                ax.set_title('Visualisasi Fluktuasi Konsentrasi PM2.5 dan Proyeksi ke Depan', fontsize=14, pad=15, color='#0f172a')
                ax.set_xlabel('Langkah Waktu (Jam)', fontsize=11, color='#475569')
                ax.set_ylabel('Konsentrasi PM2.5 (ug/m3)', fontsize=11, color='#475569')
                ax.set_xticks(range(1, 32, 2))
                ax.grid(True, linestyle=':', alpha=0.5)
                ax.legend(loc='upper left', facecolor='#ffffff', edgecolor='#e2e8f0', labelcolor='#0f172a')
                
                # Set warna font chart agar sesuai dengan dashboard light
                ax.tick_params(colors='#475569')
                fig.patch.set_facecolor('#ffffff')
                ax.set_facecolor('#f8fafc')
                
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"Gagal melakukan peramalan: {str(e)}")
    else:
        st.warning("Silakan muat berkas model lstm_pollution_model.keras dan scaler_pollution.pkl terlebih dahulu.")
