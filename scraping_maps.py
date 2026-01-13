from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import pandas as pd
import re

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ================== SETUP ==================
driver = webdriver.Chrome()
wait = WebDriverWait(driver, 10)

links = [
    "https://www.google.com/maps/search/wisata+gunung++batu+malang"
]

data = []
max_data_per_link = 20

# ================== HELPER ==================
def safe_text(xpath):
    try:
        return driver.find_element(By.XPATH, xpath).text
    except:
        return ""

def safe_attr(xpath, attr):
    try:
        return driver.find_element(By.XPATH, xpath).get_attribute(attr)
    except:
        return ""

# ================== SCRAPING ==================
for link in links:
    print(f"\n🔍 Membuka: {link}")
    driver.get(link)
    time.sleep(8)

    collected = 0

    while collected < max_data_per_link:
        cards = driver.find_elements(By.XPATH, "//div[@role='article']")

        for i in range(len(cards)):
            if collected >= max_data_per_link:
                break

            try:
                cards = driver.find_elements(By.XPATH, "//div[@role='article']")
                driver.execute_script(
                    "arguments[0].scrollIntoView({block:'center'});",
                    cards[i]
                )
                time.sleep(1)
                cards[i].click()
                time.sleep(5)

                # ===== AMBIL DATA =====
                name = safe_text("//h1[contains(@class,'DUwDvf')]")
                category = safe_text("//button[contains(@aria-label,'Kategori')]")
                address = safe_text("//button[contains(@aria-label,'Alamat')]")
                phone = safe_text("//button[contains(@aria-label,'Telepon')]")
                website = safe_attr("//a[contains(@aria-label,'Situs')]", "href")

                rating_raw = safe_text("//span[contains(@aria-label,'bintang')]")
                review_raw = safe_text("//span[contains(text(),'ulasan')]")
                image = safe_attr("(//img[contains(@src,'googleusercontent')])[1]", "src")

                # ===== KOORDINAT =====
                lat, lon = "", ""
                url = driver.current_url
                if "@" in url:
                    try:
                        coord = url.split("@")[1].split(",")
                        lat, lon = coord[0], coord[1]
                    except:
                        pass

                # ===== CLEAN DATA =====
                try:
                    rating = float(rating_raw.replace(",", ".")[:3])
                except:
                    rating = 0

                review_digits = re.sub(r"\D", "", review_raw)
                review_count = int(review_digits) if review_digits else 0

                photo_available = 1 if image else 0

                # ===== SIMPAN DATA =====
                if name and name not in [d["name"] for d in data]:
                    data.append({
                        "name": name,
                        "category": category,
                        "address": address,
                        "phone": phone,
                        "website": website,
                        "rating": rating,
                        "review_count": review_count,
                        "photo_available": photo_available,
                        "latitude": lat,
                        "longitude": lon
                    })

                    collected += 1
                    print(f"[{len(data)}] ✔ {name}")

            except:
                print("⚠️ Skip")

        try:
            driver.execute_script(
                "document.querySelector('div[role=\"feed\"]').scrollBy(0,1500)"
            )
            time.sleep(3)
        except:
            break

driver.quit()

# ================== DATAFRAME ==================
df = pd.DataFrame(data)

# ================== NORMALISASI & SCORING ==================
max_review = df["review_count"].max()
if max_review == 0:
    max_review = 1

df["rating_score"] = df["rating"] / 5
df["review_score"] = df["review_count"] / max_review
df["photo_score"] = df["photo_available"]

# Skor Instagramable (gabungan)
df["instagramable_score"] = (
    (df["rating_score"] * 0.5) +
    (df["review_score"] * 0.3) +
    (df["photo_score"] * 0.2)
)

# ================== CLUSTERING 1 ==================
# Berdasarkan skor instagramable
features_all = df[[
    "rating_score",
    "review_score",
    "photo_score",
    "instagramable_score"
]]

scaler_all = StandardScaler()
scaled_all = scaler_all.fit_transform(features_all)

kmeans_all = KMeans(n_clusters=3, random_state=42)
df["cluster_id"] = kmeans_all.fit_predict(scaled_all)

df["cluster_label"] = df["cluster_id"].map({
    0: "Kurang Instagramable",
    1: "Cukup Instagramable",
    2: "Sangat Instagramable"
})

# ================== CLUSTERING 2 (TAMBAHAN) ==================
# Fokus Foto & Review Online
features_foto_review = df[[
    "review_score",
    "photo_score",
    "rating_score"
]]

scaler_fr = StandardScaler()
scaled_fr = scaler_fr.fit_transform(features_foto_review)

kmeans_fr = KMeans(n_clusters=3, random_state=42)
df["cluster_foto_review_id"] = kmeans_fr.fit_predict(scaled_fr)

df["cluster_foto_review_label"] = df["cluster_foto_review_id"].map({
    0: "Kurang Instagramable (Foto & Review)",
    1: "Cukup Instagramable (Foto & Review)",
    2: "Sangat Instagramable (Foto & Review)"
})

df["spot_instagramable_foto_review"] = df[
    "cluster_foto_review_label"
].apply(
    lambda x: "Ya" if "Sangat Instagramable" in x else "Tidak"
)

# ================== SIMPAN EXCEL ==================
df.to_excel(
    "Clustering_Spot_Instagramable_Wisata_Malang.xlsx",
    index=False
)

print("\n✅ SCRAPING & CLUSTERING SPOT INSTAGRAMABLE SELESAI")
