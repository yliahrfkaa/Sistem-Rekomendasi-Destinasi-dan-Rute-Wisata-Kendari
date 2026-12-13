import heapq
import os
import re
import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Rekomendasi Destinasi & Rute Wisata Kota Kendari",
    page_icon="🗺️",
    layout="wide",
)


def normalisasi_kunci(teks):
    s = str(teks).lower().strip()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def bersih_kat(k):
    k_low = (
        str(k)
        .lower()
        .replace("y_wisata", "")
        .replace("wisata", "")
        .replace("_", " ")
        .strip()
    )
    return k_low


@st.cache_resource
def muat_artefak(path="model_wisata_kendari.joblib"):
    return joblib.load(path)


@st.cache_data
def muat_atribut_destinasi(excel_path="DATA ATRIBUT FIX.xlsx"):
    if not os.path.exists(excel_path):
        return pd.DataFrame(), {}

    df_attr = pd.read_excel(excel_path, sheet_name="Data_Atribut_Destinasi")
    lookup = {}
    for _, row in df_attr.iterrows():
        nama_asli = str(row.get("Nama Destinasi", "")).strip()
        id_asli = str(row.get("ID Destinasi", "")).strip()
        info = {
            "ID Destinasi": id_asli,
            "Nama Destinasi": nama_asli,
            "Kategori Wisata": str(row.get("Kategori Wisata", "-")).strip(),
            "Kecamatan": str(row.get("Kecamatan", "-")).strip(),
            "Harga Tiket (Rp)": row.get("Harga Tiket (Rp)", 0),
            "Rating": row.get("Rating", "-"),
            "Jumlah Ulasan": row.get("Jumlah Ulasan", "-"),
            "Jam Operasional": str(row.get("Jam Operasional", "-")).strip(),
            "Fasilitas": str(row.get("Fasilitas", "-")).strip(),
        }
        if nama_asli:
            lookup[normalisasi_kunci(nama_asli)] = info
        if id_asli:
            lookup[normalisasi_kunci(id_asli)] = info

    alias_kunci = {
        normalisasi_kunci("Tugu_MTQ"): normalisasi_kunci("Tugu Religi Sultra (Eks MTQ Square)"),
        normalisasi_kunci("Hutan_Kota_Kendari"): normalisasi_kunci("Kebun Raya Kendari"),
        normalisasi_kunci("Tracking_Mangrove_Lahundape"): normalisasi_kunci("Tracking Mangrove Lahundape"),
    }
    for alias, target in alias_kunci.items():
        if target in lookup and alias not in lookup:
            lookup[alias] = lookup[target]

    return df_attr, lookup


@st.cache_data
def muat_koordinat_node(excel_path="DATA NODES UCS.xlsx"):
    koordinat_default = {
        "Tugu_MTQ": (-3.9675, 122.5150),
        "Pantai_Nambo": (-4.0358, 122.6203),
        "Kebun_Raya_Kendari": (-4.0308, 122.4956),
        "Air_Terjun_Nanga-Nanga": (-4.0595, 122.6062),
        "Puncak_Amarilis": (-3.9742, 122.5018),
        "Taman_Bakau_Kendari": (-3.9689, 122.5094),
        "Tracking_Mangrove_Lahundape": (-3.9650, 122.5042),
        "Pantai_Maya_Ria_Kasilampe": (-3.9805, 122.5872),
        "Kendari_Beach": (-3.9765, 122.5594),
        "Masjid_Al-Alam": (-3.9912, 122.5488),
        "Wisata_Anjungan_Teluk_Kendari": (-3.9748, 122.5442),
        "Tugu_Religi_Sultra": (-3.9675, 122.5150),
        "Taman_Kota_Kendari": (-3.9698, 122.5162),
        "Taman_Teratai": (-3.9735, 122.5230),
        "Museum_Negeri_Sultra": (-3.9875, 122.5185),
        "Taman_Budaya_Sultra": (-3.9860, 122.5160),
        "CitraLand_Waterpark": (-4.0185, 122.5920),
        "Pantai_Karang_Purirano": (-3.9825, 122.5950),
        "Makam_Raja_Sao-Sao": (-4.0155, 122.5145),
        "RTH_Papalimba_Puday": (-4.0285, 122.6125),
        "RM_Kampung_Bakau": (-4.0055, 122.5360),
        "Masjid_Raya_Al-Kautsar": (-3.9640, 122.5130),
        "Pura_Penataran_Agung_Jagadhita": (-3.9840, 122.5120),
        "Mantara_Waterpark_Kendari": (-3.9520, 122.4870),
    }

    if not os.path.exists(excel_path):
        return koordinat_default

    try:
        df_nodes = pd.read_excel(excel_path)
        cols_lower = {c.lower().strip(): c for c in df_nodes.columns}
        col_node = next(
            (cols_lower[k] for k in cols_lower if any(w in k for w in ["node", "nama", "destinasi", "tempat", "lokasi"])),
            df_nodes.columns[0],
        )
        col_lat = next((cols_lower[k] for k in cols_lower if "lat" in k or "lintang" in k), None)
        col_lon = next((cols_lower[k] for k in cols_lower if "lon" in k or "lng" in k or "bujur" in k), None)

        if col_lat and col_lon:
            hasil = dict(koordinat_default)
            for _, row in df_nodes.iterrows():
                nama = str(row[col_node]).strip()
                lat = pd.to_numeric(row[col_lat], errors="coerce")
                lon = pd.to_numeric(row[col_lon], errors="coerce")
                if nama and pd.notna(lat) and pd.notna(lon):
                    hasil[nama] = (float(lat), float(lon))
            return hasil
    except Exception:
        pass

    return koordinat_default


def jalankan_ucs(graf, start, tujuan_kandidat):
    frontier = [(0.0, start, [start])]
    visited = {}

    while frontier:
        biaya, node, jalur = heapq.heappop(frontier)
        if node in tujuan_kandidat:
            return jalur, biaya, node
        if node in visited and visited[node] <= biaya:
            continue
        visited[node] = biaya

        for tetangga, bobot in graf.get(node, {}).items():
            biaya_baru = biaya + bobot
            if tetangga not in visited or biaya_baru < visited[tetangga]:
                heapq.heappush(frontier, (biaya_baru, tetangga, jalur + [tetangga]))

    return None, float("inf"), None


def ambil_info_node(node, lookup_attr):
    return lookup_attr.get(normalisasi_kunci(node), {})


def jarak_km(n1, n2, koordinat_map):
    if n1 not in koordinat_map or n2 not in koordinat_map:
        return 5.0
    lat1, lon1 = koordinat_map[n1]
    lat2, lon2 = koordinat_map[n2]
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def buat_peta_rute(koordinat_map, kategori_node, lookup_attr, titik_awal, jalur_terbaik, daftar_kandidat):
    pusat = koordinat_map.get(titik_awal, (-3.9778, 122.5151))
    peta = folium.Map(location=pusat, zoom_start=12, tiles="OpenStreetMap")

    tujuan_akhir = jalur_terbaik[-1] if (jalur_terbaik and len(jalur_terbaik) >= 1) else None
    titik_transit = set(jalur_terbaik[1:-1]) if (jalur_terbaik and len(jalur_terbaik) > 2) else set()

    for node, (lat, lon) in koordinat_map.items():
        if str(node).lower() == "titik_awal" and node != titik_awal:
            continue
        if node == titik_awal:
            continue

        info = ambil_info_node(node, lookup_attr)
        nama_tampil = info.get("Nama Destinasi") or node
        kat_tampil = info.get("Kategori Wisata") or kategori_node.get(node, "Titik Rute")
        kec_tampil = info.get("Kecamatan", "-")
        tiket_tampil = info.get("Harga Tiket (Rp)", "-")
        rating_tampil = info.get("Rating", "-")

        if node == tujuan_akhir:
            warna, ikon, status = "red", "flag", "Tujuan Optimal UCS"
        elif node in titik_transit:
            warna, ikon, status = "orange", "map-marker", "Titik Transit Rute"
        elif node in daftar_kandidat:
            warna, ikon, status = "blue", "info-sign", "Kandidat Kategori Sesuai"
        else:
            warna, ikon, status = "gray", "map-marker", "Node Wisata Lain"

        popup_html = (
            f"<b>{nama_tampil}</b><br>"
            f"Status: {status}<br>"
            f"Kategori: {kat_tampil}<br>"
            f"Kecamatan: {kec_tampil}<br>"
            f"Tiket: Rp{tiket_tampil} | Rating: {rating_tampil}"
        )

        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{nama_tampil} ({status})",
            icon=folium.Icon(color=warna, icon=ikon),
        ).add_to(peta)

    if jalur_terbaik and len(jalur_terbaik) >= 2:
        titik_garis = [koordinat_map[n] for n in jalur_terbaik if n in koordinat_map]
        if len(titik_garis) >= 2:
            folium.PolyLine(
                locations=titik_garis,
                color="#e63946",
                weight=5,
                opacity=0.85,
                tooltip="Rute Optimal UCS: " + " → ".join(jalur_terbaik),
            ).add_to(peta)

    if titik_awal in koordinat_map:
        lat_awal, lon_awal = koordinat_map[titik_awal]
        if tujuan_akhir and tujuan_akhir in koordinat_map:
            lat_tuj, lon_tuj = koordinat_map[tujuan_akhir]
            if abs(lat_awal - lat_tuj) < 1e-6 and abs(lon_awal - lon_tuj) < 1e-6:
                lat_awal += 0.0005
                lon_awal -= 0.0005

        info_awal = ambil_info_node(titik_awal, lookup_attr)
        nama_awal = info_awal.get("Nama Destinasi") or titik_awal
        popup_awal = (
            f"<b>{nama_awal}</b><br>"
            f"Status: <b>Titik Awal</b><br>"
            f"Node: {titik_awal}"
        )

        folium.CircleMarker(
            location=[lat_awal, lon_awal],
            radius=12,
            color="#1b5e20",
            weight=3,
            fill=True,
            fill_color="#2e7d32",
            fill_opacity=0.35,
        ).add_to(peta)

        folium.Marker(
            location=[lat_awal, lon_awal],
            popup=folium.Popup(popup_awal, max_width=260),
            tooltip=f"{nama_awal} (Titik Awal)",
            icon=folium.Icon(color="green", icon="play"),
        ).add_to(peta)

    return peta


st.title("Sistem Rekomendasi Destinasi & Rute Wisata Kota Kendari")
st.caption(
    "Klasifikasi Multilabel (Random Forest & Gradient Boosting) + Uniform Cost Search (UCS)"
)

try:
    artefak = muat_artefak("model_wisata_kendari.joblib")
except FileNotFoundError:
    st.error(
        "File 'model_wisata_kendari.joblib' tidak ditemukan. Pastikan file berada di folder yang sama dengan app.py."
    )
    st.stop()

rf_model = artefak["rf_model"]
gb_model = artefak["gb_model"]
x_cols = artefak["x_cols"]
y_cols = artefak["y_cols"]
graf_wisata = artefak["graf_wisata"]
kategori_node = artefak["kategori_node"]
X_sample = artefak.get("X_sample")

df_atribut, lookup_atribut = muat_atribut_destinasi("DATA ATRIBUT FIX.xlsx")
koordinat_node = muat_koordinat_node("DATA NODES UCS.xlsx")

st.sidebar.header("Pengaturan Model & Rute")
pilihan_model = st.sidebar.selectbox(
    "Pilih Algoritma ML", ["Random Forest", "Gradient Boosting"]
)
faktor_bobot = st.sidebar.slider(
    "Faktor Bobot Jarak/Biaya UCS",
    min_value=0.5,
    max_value=2.0,
    value=1.0,
    step=0.1,
)
daftar_node = [n for n in graf_wisata.keys() if str(n).lower() != "titik_awal"]
if not daftar_node:
    daftar_node = list(graf_wisata.keys())
titik_awal = st.sidebar.selectbox("Titik Awal", daftar_node, index=0)

with st.expander("Lihat Katalog 23 Destinasi (DATA ATRIBUT FIX.xlsx)"):
    if not df_atribut.empty:
        st.dataframe(df_atribut, use_container_width=True)
    else:
        st.info("File 'DATA ATRIBUT FIX.xlsx' belum ditemukan di folder proyek.")

st.subheader("1. Masukkan Profil / Preferensi Wisatawan")

kol_anggaran = [c for c in x_cols if c.lower().startswith("anggaran_")]
kol_pertimbangan = [c for c in x_cols if c.lower().startswith("pertimbangan_")]
kol_fasilitas = [c for c in x_cols if c.lower().startswith("fasilitas_")]
kol_tersembunyi = {c for c in x_cols if c.lower().startswith("frekuensi_")}
kol_lainnya = [
    c
    for c in x_cols
    if c not in set(kol_anggaran + kol_pertimbangan + kol_fasilitas) | kol_tersembunyi
]

input_data = {c: 0 for c in x_cols}

opsi_jenis_wisata = [
    "Alam",
    "Buatan",
    "Religi",
    "Pantai",
    "Kuliner",
    "Sejarah & Budaya",
]
pilih_jenis_wisata = st.multiselect(
    "Jenis Wisata yang Diinginkan (opsional — kosongkan untuk mengikuti prediksi model ML):",
    options=opsi_jenis_wisata,
    default=[],
)

c_kiri, c_kanan = st.columns(2)

with c_kiri:
    if kol_anggaran:
        label_map_ang = {
            c: c.split("_", 1)[1].replace("_", " ") for c in kol_anggaran
        }
        opsi_ang = ["(Tidak dipilih)"] + list(label_map_ang.values())
        default_ang = "(Tidak dipilih)"
        if X_sample is not None:
            for c in kol_anggaran:
                if c in X_sample.columns and round(float(X_sample[c].median())) == 1:
                    default_ang = label_map_ang[c]
                    break
        idx_ang = opsi_ang.index(default_ang) if default_ang in opsi_ang else 0
        pilih_ang = st.selectbox("Kisaran Anggaran", opsi_ang, index=idx_ang)
        for c, lbl in label_map_ang.items():
            input_data[c] = 1 if lbl == pilih_ang else 0

with c_kanan:
    if kol_pertimbangan:
        st.write("**Faktor Pertimbangan Wisatawan:**")
        for c in kol_pertimbangan:
            lbl = c.split("_", 1)[1].replace("_", " ")
            default_centang = False
            if X_sample is not None and c in X_sample.columns:
                default_centang = bool(round(float(X_sample[c].median())) == 1)
            input_data[c] = 1 if st.checkbox(lbl, value=default_centang, key=f"chk_{c}") else 0

if kol_fasilitas:
    st.write("**Fasilitas yang Diinginkan:**")
    fas_cols = st.columns(3)
    for idx, c in enumerate(kol_fasilitas):
        lbl = c.split("_", 1)[1].replace("_", " ")
        default_fas = False
        if X_sample is not None and c in X_sample.columns:
            default_fas = bool(round(float(X_sample[c].median())) == 1)
        with fas_cols[idx % 3]:
            input_data[c] = 1 if st.checkbox(lbl, value=default_fas, key=f"chk_{c}") else 0

for c in kol_lainnya:
    if X_sample is not None and c in X_sample.columns:
        serie = X_sample[c].dropna()
        val_min = float(serie.min()) if not serie.empty else 0.0
        val_max = float(serie.max()) if not serie.empty else 10.0
        val_med = float(serie.median()) if not serie.empty else 0.0
        if val_min == val_max:
            val_max = val_min + 1.0
        if np.issubdtype(X_sample[c].dtype, np.integer):
            input_data[c] = st.number_input(
                c,
                min_value=int(val_min),
                max_value=int(val_max),
                value=int(round(val_med)),
                step=1,
            )
        else:
            input_data[c] = st.number_input(
                c, min_value=val_min, max_value=val_max, value=round(val_med, 2)
            )
    else:
        input_data[c] = st.number_input(c, value=0.0)

if "sudah_prediksi" not in st.session_state:
    st.session_state.sudah_prediksi = False

if st.button("Prediksi Kategori & Cari Rute Terbaik", type="primary"):
    st.session_state.sudah_prediksi = True

if st.session_state.sudah_prediksi:
    df_input = pd.DataFrame([input_data])[x_cols]
    model_aktif = rf_model if pilihan_model == "Random Forest" else gb_model

    pred_biner = model_aktif.predict(df_input)[0]
    probs = []
    for est in model_aktif.estimators_:
        proba_mat = est.predict_proba(df_input)[0]
        probs.append(float(proba_mat[1]) if len(proba_mat) > 1 else float(proba_mat[0]))

    kategori_model = [col for col, v in zip(y_cols, pred_biner) if int(v) == 1]
    if not kategori_model:
        kategori_model = [y_cols[int(np.argmax(probs))]]

    kategori_aktif = pilih_jenis_wisata if pilih_jenis_wisata else kategori_model
    kat_aktif_bersih = {bersih_kat(k) for k in kategori_aktif}

    def cocok_kategori(kat_node):
        kn = bersih_kat(kat_node)
        return any(kn in ka or ka in kn for ka in kat_aktif_bersih if ka and kn)

    graf_terbobot = {
        u: {v: round(w * faktor_bobot, 2) for v, w in tetangga.items()}
        for u, tetangga in graf_wisata.items()
    }

    semua_kandidat = list(
        dict.fromkeys(list(graf_wisata.keys()) + list(koordinat_node.keys()))
    )
    tujuan_kandidat = []
    for node in semua_kandidat:
        if node == titik_awal or str(node).lower() == "titik_awal":
            continue
        info_d = ambil_info_node(node, lookup_atribut)
        kat_d = info_d.get("Kategori Wisata") or kategori_node.get(node, "")
        if cocok_kategori(kat_d):
            tujuan_kandidat.append(node)

    if not tujuan_kandidat:
        tujuan_kandidat = [
            n for n in semua_kandidat if n != titik_awal and str(n).lower() != "titik_awal"
        ]

    hasil_rute = []
    for dest in tujuan_kandidat:
        jalur_d, biaya_d, _ = jalankan_ucs(graf_terbobot, titik_awal, {dest})
        if jalur_d:
            total_b = round(float(biaya_d), 2)
            jalur_tampil = jalur_d
        else:
            est_biaya = jarak_km(titik_awal, dest, koordinat_node) * faktor_bobot
            total_b = round(est_biaya, 2)
            jalur_tampil = [titik_awal, dest]

        info_d = ambil_info_node(dest, lookup_atribut)
        hasil_rute.append(
            {
                "ID": info_d.get("ID Destinasi", "-"),
                "Node_Graf": dest,
                "Nama Destinasi": info_d.get("Nama Destinasi") or dest,
                "Kategori Wisata": info_d.get("Kategori Wisata") or kategori_node.get(dest, "-"),
                "Kecamatan": info_d.get("Kecamatan", "-"),
                "Harga Tiket (Rp)": info_d.get("Harga Tiket (Rp)", "-"),
                "Rating": info_d.get("Rating", "-"),
                "Jam Operasional": info_d.get("Jam Operasional", "-"),
                "Fasilitas": info_d.get("Fasilitas", "-"),
                "Total_Biaya_Jarak": total_b,
                "Jalur_UCS": " → ".join(jalur_tampil),
                "_jalur_list": jalur_tampil,
            }
        )

    hasil_rute = sorted(hasil_rute, key=lambda x: x["Total_Biaya_Jarak"])
    terbaik = hasil_rute[0] if hasil_rute else None

    st.subheader("2. Hasil Prediksi & Pencarian Rute UCS")
    m1, m2, m3 = st.columns(3)
    m1.metric("Model ML", pilihan_model)
    m2.metric("Destinasi Terbaik (UCS)", terbaik["Nama Destinasi"] if terbaik else "-")
    m3.metric(
        "Total Biaya/Jarak Terbaik",
        f"{terbaik['Total_Biaya_Jarak']:.2f}" if terbaik else "Tidak ditemukan",
    )

    st.write("**Kategori Wisata Terprediksi / Dipilih:**", ", ".join(kategori_aktif))
    if terbaik:
        st.success("**Jalur Optimal UCS (Biaya Terendah):** " + terbaik["Jalur_UCS"])
    else:
        st.warning("Tidak ada jalur yang menghubungkan titik awal ke kandidat tujuan.")

    st.subheader("3. Peta Interaktif Destinasi & Jalur Rute Optimal (UCS)")
    st.caption(
        "Hijau: Titik Awal | Merah: Tujuan Optimal UCS | Oranye: Titik Transit | Biru: Kandidat Destinasi Sesuai Kategori"
    )
    peta_wisata = buat_peta_rute(
        koordinat_node,
        kategori_node,
        lookup_atribut,
        titik_awal,
        terbaik["_jalur_list"] if terbaik else None,
        set(tujuan_kandidat),
    )
    st_folium(peta_wisata, width=1100, height=500, returned_objects=[])

    if hasil_rute:
        st.subheader("4. Daftar Destinasi Kandidat & Atribut Lengkap (DATA ATRIBUT FIX.xlsx)")
        df_rute_tampil = pd.DataFrame(hasil_rute).drop(columns=["_jalur_list"])
        st.dataframe(df_rute_tampil, use_container_width=True)

    st.subheader("5. Probabilitas per Kategori Target")
    df_prob = (
        pd.DataFrame(
            {
                "Kategori_Target": y_cols,
                "Probabilitas": [round(p, 4) for p in probs],
                "Prediksi_Biner": [int(v) for v in pred_biner],
            }
        )
        .sort_values(by="Probabilitas", ascending=False)
        .reset_index(drop=True)
    )
    st.dataframe(df_prob, use_container_width=True)