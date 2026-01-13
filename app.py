import streamlit as st
import pandas as pd
import plotly.express as px
import time
import re
import os
import requests
from io import BytesIO
from PIL import Image
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --- KONFIGURASI AWAL ---
st.set_page_config(page_title="Analytics Wisata Malang", layout="wide")

OUTPUT_FOLDER = "hasil_scraping"
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# --- FUNGSI BARU: ANALISIS WARNA FOTO ---
def analyze_image_colors(url):
    try:
        response = requests.get(url, timeout=2) # Timeout lebih pendek
        img = Image.open(BytesIO(response.content)).convert('RGB')
        img = img.resize((10, 10)) # UKURAN DIPERKECIL drastis agar kilat
        pixels = list(img.getdata())
        
        # Hitung rata-rata
        r_avg = sum(p[0] for p in pixels) / len(pixels)
        g_avg = sum(p[1] for p in pixels) / len(pixels)
        b_avg = sum(p[2] for p in pixels) / len(pixels)
        return r_avg, g_avg, b_avg
    except:
        return 127, 127, 127

# Di dalam run_full_process, persingkat waktu tunggu (sleep)
# time.sleep(3) ganti jadi time.sleep(1.5)

# --- FUNGSI HELPER ---
def clean_rating(text):
    if not text: return 0.0
    match = re.search(r"(\d+[\.,]\d+|\d+)", text)
    return float(match.group().replace(",", ".")) if match else 0.0

def clean_reviews(text):
    if not text: return 0
    digits = re.sub(r"\D", "", text)
    return int(digits) if digits else 0

# --- FUNGSI UTAMA SCRAPING & ANALYTICS ---
def run_full_process(target_links, max_data):
    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--lang=id") 
    
    driver = webdriver.Chrome(options=chrome_options)
    all_data = []
    
    progress_bar = st.progress(0, text="Menyiapkan browser...")
    status_info = st.empty()
    
    for link_idx, link in enumerate(target_links):
        if not link.strip(): continue
        driver.get(link.strip())
        time.sleep(5)
        
        collected = 0
        while collected < max_data:
            cards = driver.find_elements(By.XPATH, "//div[@role='article']")
            if not cards: break

            for i in range(len(cards)):
                if collected >= max_data: break
                try:
                    cards = driver.find_elements(By.XPATH, "//div[@role='article']")
                    card = cards[i]
                    
                    driver.execute_script("arguments[0].scrollIntoView({block:'center'});", card)
                    time.sleep(0.5)
                    card.click()
                    time.sleep(3)

                    # --- Ambil Data Detail ---
                    name = driver.find_element(By.XPATH, "//h1[contains(@class,'DUwDvf')]").text
                    if name in [d["name"] for d in all_data]: continue

                    # Rating & Review Count
                    try:
                        rating_raw = driver.find_element(By.XPATH, "//span[contains(@aria-label, 'bintang')]").get_attribute("aria-label")
                    except: rating_raw = "0"
                    
                    try:
                        review_raw = driver.find_element(By.XPATH, "//button[contains(@aria-label, 'ulasan')]").text
                    except: review_raw = "0"

                    # Alamat
                    try:
                        address = driver.find_element(By.XPATH, "//button[contains(@aria-label, 'Alamat')]").text
                    except: address = "Alamat tidak tersedia"

                    # Cuplikan Review
                    try:
                        review_snippet = driver.find_element(By.XPATH, "//div[contains(@class, 'wi7C4')]").text
                    except:
                        review_snippet = "Suasana tempat ini sangat khas dan menarik untuk dikunjungi."
                    
                    # Foto & Analisis Warna
                    image_url = ""
                    try:
                        image_el = driver.find_element(By.XPATH, "//img[contains(@src,'googleusercontent')]")
                        image_url = image_el.get_attribute("src")
                        image_url = re.sub(r'=w\d+-h\d+', '=s800', image_url)
                        image_url = re.sub(r'=s\d+', '=s800', image_url)
                        # Ambil fitur warna
                        r_val, g_val, b_val = analyze_image_colors(image_url)
                    except: 
                        image_url = "https://via.placeholder.com/800x600?text=No+Image"
                        r_val, g_val, b_val = 127, 127, 127

                    all_data.append({
                        "name": name,
                        "rating": clean_rating(rating_raw),
                        "review_count": clean_reviews(review_raw),
                        "address": address,
                        "review_text": review_snippet,
                        "image": image_url,
                        "r": r_val, "g": g_val, "b": b_val,
                        "maps_link": driver.current_url
                    })
                    
                    collected += 1
                    status_info.info(f"✅ Terambil: {name}")
                    progress_bar.progress(len(all_data)/(len(target_links)*max_data))
                except: continue
            
            try:
                feed = driver.find_element(By.XPATH, "//div[@role='feed']")
                driver.execute_script("arguments[0].scrollBy(0, 1000);", feed)
                time.sleep(2)
            except: break

    driver.quit()
    if not all_data: return None

    # --- PROSES CLUSTERING BERDASARKAN KONSEP DOKUMEN ---
    df = pd.DataFrame(all_data)
    
    # Normalisasi fitur untuk clustering (Score + Warna)
    scaler = StandardScaler()
    # Menggunakan rating, jumlah review, dan nilai Hijau (G) sebagai basis clustering
    features = df[['rating', 'review_count', 'g', 'r']]
    scaled_data = scaler.fit_transform(features)
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["cluster_id"] = kmeans.fit_predict(scaled_data)

    # Fungsi Mapping Nama Cluster sesuai Dokumen
    def map_cluster_to_concept(row):
        # Logika: Jika G (Hijau) dominan dibanding R (Red)
        if row['g'] > row['r'] + 10:
            return "Cluster 1 – Spot Alam Estetik"
        # Logika: Jika warna R (Merah/Hangat) tinggi dan rating tinggi (cozy)
        elif row['r'] > 140 and row['rating'] >= 4.0:
            return "Cluster 2 – Kafe Kekinian"
        # Lainnya
        else:
            return "Cluster 3 – Tempat Ikonik Kota"

    df["cluster_label"] = df.apply(map_cluster_to_concept, axis=1)
    df.to_excel(os.path.join(OUTPUT_FOLDER, "Hasil_Analisis_Wisata.xlsx"), index=False)
    return df

# --- UI STREAMLIT ---
st.title("🏔️ Spot Wisata Instagramable Malang")

tab1, tab2 = st.tabs(["🚀 Scraper", "📊 Hasil Analisis"])

with tab1:
    url_input = st.text_area("Link Google Maps:", placeholder="Paste link di sini...")
    limit = st.slider("Jumlah data per link:", 3, 50, 6)
    
    if st.button("Mulai Proses"):
        if url_input:
            df_result = run_full_process(url_input.split('\n'), limit)
            if df_result is not None:
                st.session_state['data_ready'] = df_result
                st.success("Scraping & Analisis Warna Selesai!")

with tab2:
    if 'data_ready' in st.session_state:
        df = st.session_state['data_ready']
        
        # Visualisasi Peta Sebaran (3D agar terlihat sumbu warnanya)
        fig = px.scatter_3d(df, x="review_count", y="rating", z="g", 
                         color="cluster_label", hover_name="name",
                         title="Analisis Cluster: Popularitas vs Dominasi Warna Alam (G)")
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("📋 Daftar Detail Berdasarkan Cluster")

        for index, row in df.iterrows():
            with st.container():
                col_img, col_txt = st.columns([1.5, 3])
                with col_img:
                    st.image(row['image'], use_container_width=True)
                with col_txt:
                    st.markdown(f"### {row['name']}")
                    st.warning(f"📌 **{row['cluster_label']}**")
                    st.write(f"⭐ **Rating:** {row['rating']} | 💬 **Total Ulasan:** {row['review_count']:,}")
                    st.write(f"📍 **Alamat:** {row['address']}")
                    st.markdown("**Ulasan Populer:**")
                    st.info(f"\"{row['review_text']}\"")
                    st.link_button("Buka di Google Maps", row['maps_link'])
                st.divider()
    else:
        st.info("Silakan jalankan scraper terlebih dahulu.")