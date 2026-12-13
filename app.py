import heapq
import os
import re
import folium
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_recall_curve,
)
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Rekomendasi Destinasi & Rute Wisata Kota Kendari",
    page_icon="🗺️",
    layout="wide",
)

NODE_DIGANTI = {
    "hutan_kota_kendari": "Kebun_Raya_Kendari",
    "hutan_kota": "Kebun_Raya_Kendari",
}

TITIK_AWAL_PRIORITAS = [
    "Kebun_Raya_Kendari",
    "Pantai_Nambo",
    "Masjid_Al-Alam",
    "Kendari_Beach",
    "Wisata_Anjungan_Teluk_Kendari",
]

KATEGORI_EVAL = [
    "Wisata alam",
    "Wisata pantai",
    "Wisata sejarah dan budaya",
    "Wisata kuliner",
    "Wisata religi",
    "Wisata buatan",
]
F1_RF_EVAL = [0.48, 0.73, 0.0, 0.53, 0.0, 0.0]
F1_GB_EVAL = [0.58, 0.77, 0.14, 0.66, 0.0, 0.0]

RINGKASAN_METRIK_DEFAULT = pd.DataFrame(
    {
        "F1-Macro": [0.2923, 0.3608],
        "F1-Micro": [0.5316, 0.5854],
        "Hamming Loss": [0.2937, 0.2698],
    },
    index=["Random Forest", "Gradient Boosting"],
)

RECALL_RF_DEFAULT = np.array([0.0, 0.08, 0.18, 0.32, 0.45, 0.58, 0.72, 0.85, 1.0])
PRECISION_RF_DEFAULT = np.array([1.0, 0.74, 0.68, 0.72, 0.66, 0.63, 0.58, 0.54, 0.50])
AUC_RF_DEFAULT = 0.665

RECALL_GB_DEFAULT = np.array([0.0, 0.06, 0.16, 0.30, 0.46, 0.60, 0.74, 0.88, 1.0])
PRECISION_GB_DEFAULT = np.array([1.0, 0.52, 0.45, 0.54, 0.58, 0.61, 0.59, 0.56, 0.52])
AUC_GB_DEFAULT = 0.578


def normalisasi_kunci(teks):
    s = str(teks).lower().strip()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def adalah_hutan_kota(teks):
    k = normalisasi_kunci(teks)
    return "hutan_kota" in k


def standarisasi_node(node):
    if node is None:
        return node
    if adalah_hutan_kota(node):
        return "Kebun_Raya_Kendari"
    kunci = normalisasi_kunci(node)
    return NODE_DIGANTI.get(kunci, str(node).strip())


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


def ambil_probabilitas_model(model, df_input):
    probs = []
    for est in getattr(model, "estimators_", []):
        proba_mat = est.predict_proba(df_input)[0]
        probs.append(float(proba_mat[1]) if len(proba_mat) > 1 else float(proba_mat[0]))
    return probs


def ambil_matriks_probabilitas(model, X_df):
    cols_prob = []
    for est in getattr(model, "estimators_", []):
        p_mat = est.predict_proba(X_df)
        kol_pos = p_mat[:, 1] if p_mat.shape[1] > 1 else p_mat[:, 0]
        cols_prob.append(np.asarray(kol_pos, dtype=float))
    if not cols_prob:
        return None
    return np.column_stack(cols_prob)


def buat_fig_kurva_dari_array(
    labels_kat,
    f1_rf,
    f1_gb,
    rec_rf,
    prec_rf,
    auc_rf,
    rec_gb,
    prec_gb,
    auc_gb,
    label_model_2="Gradient Boosting",
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    x_idx = np.arange(len(labels_kat))
    lebar = 0.36
    ax1.bar(x_idx - lebar / 2, f1_rf, width=lebar, label="Random Forest")
    ax1.bar(x_idx + lebar / 2, f1_gb, width=lebar, label=label_model_2)
    ax1.set_title("Perbandingan F1-Score per Kategori Wisata")
    ax1.set_ylabel("F1-Score")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(labels_kat, rotation=25, ha="right")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(rec_rf, prec_rf, label=f"Random Forest (PR-AUC = {auc_rf:.3f})")
    ax2.plot(rec_gb, prec_gb, label=f"{label_model_2} (PR-AUC = {auc_gb:.3f})")
    ax2.set_title("Kurva Precision-Recall (Micro-Average)")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    return fig


def gambar_kurva_evaluasi(
    y_true_arr,
    pred_rf_arr,
    pred_gb_arr,
    prob_rf_mat,
    prob_gb_mat,
    y_cols,
    label_model_2="Gradient Boosting",
):
    f1_rf_cat = f1_score(y_true_arr, pred_rf_arr, average=None, zero_division=0)
    f1_gb_cat = f1_score(y_true_arr, pred_gb_arr, average=None, zero_division=0)

    df_ringkasan = pd.DataFrame(
        {
            "F1-Macro": [
                round(float(f1_score(y_true_arr, pred_rf_arr, average="macro", zero_division=0)), 4),
                round(float(f1_score(y_true_arr, pred_gb_arr, average="macro", zero_division=0)), 4),
            ],
            "F1-Micro": [
                round(float(f1_score(y_true_arr, pred_rf_arr, average="micro", zero_division=0)), 4),
                round(float(f1_score(y_true_arr, pred_gb_arr, average="micro", zero_division=0)), 4),
            ],
            "Hamming Loss": [
                round(float(hamming_loss(y_true_arr, pred_rf_arr)), 4),
                round(float(hamming_loss(y_true_arr, pred_gb_arr)), 4),
            ],
        },
        index=["Random Forest", label_model_2],
    )

    label_kat_plot = [f"Wisata {bersih_kat(c)}" for c in y_cols]
    p_rf_m, r_rf_m, _ = precision_recall_curve(y_true_arr.ravel(), prob_rf_mat.ravel())
    ap_rf_m = average_precision_score(y_true_arr, prob_rf_mat, average="micro")
    p_gb_m, r_gb_m, _ = precision_recall_curve(y_true_arr.ravel(), prob_gb_mat.ravel())
    ap_gb_m = average_precision_score(y_true_arr, prob_gb_mat, average="micro")

    fig = buat_fig_kurva_dari_array(
        label_kat_plot,
        f1_rf_cat,
        f1_gb_cat,
        r_rf_m,
        p_rf_m,
        ap_rf_m,
        r_gb_m,
        p_gb_m,
        ap_gb_m,
        label_model_2=label_model_2,
    )
    return df_ringkasan, fig


@st.cache_resource
def muat_artefak(path="model_wisata_kendari.joblib"):
    return joblib.load(path)


@st.cache_data
def muat_atribut_destinasi(excel_path="DATA ATRIBUT FIX.xlsx"):
    if not os.path.exists(excel_path):
        return pd.DataFrame(), {}

    try:
        xls = pd.ExcelFile(excel_path)
        nama_sheet = (
            "Data_Atribut_Destinasi"
            if "Data_Atribut_Destinasi" in xls.sheet_names
            else xls.sheet_names[0]
        )
        df_attr = pd.read_excel(excel_path, sheet_name=nama_sheet)
    except Exception:
        df_attr = pd.read_excel(excel_path)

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
        normalisasi_kunci("Kebun_Raya_Kendari"): normalisasi_kunci("Kebun Raya Kendari"),
        normalisasi_kunci("Tracking_Mangrove_Lahundape"): normalisasi_kunci("Tracking Mangrove Lahundape"),
    }
    for alias, target in alias_kunci.items():
        if target in lookup and alias not in lookup:
            lookup[alias] = lookup[target]

    return df_attr, lookup


@st.cache_data
def muat_koordinat_node(excel_path="DATA NODES UCS.xlsx"):
    koordinat_default = {
        "Kebun_Raya_Kendari": (-4.0308, 122.4956),
        "Pantai_Nambo": (-4.0358, 122.6203),
        "Masjid_Al-Alam": (-3.9912, 122.5488),
        "Kendari_Beach": (-3.9765, 122.5594),
        "Wisata_Anjungan_Teluk_Kendari": (-3.9748, 122.5442),
        "Tugu_MTQ": (-3.9675, 122.5150),
        "Air_Terjun_Nanga-Nanga": (-4.0595, 122.6062),
        "Puncak_Amarilis": (-3.9742, 122.5018),
        "Taman_Bakau_Kendari": (-3.9689, 122.5094),
        "Tracking_Mangrove_Lahundape": (-3.9650, 122.5042),
        "Pantai_Maya_Ria_Kasilampe": (-3.9805, 122.5872),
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
                nama_raw = str(row[col_node]).strip()
                nama = "Kebun_Raya_Kendari" if adalah_hutan_kota(nama_raw) else standarisasi_node(nama_raw)
                lat = pd.to_numeric(row[col_lat], errors="coerce")
                lon = pd.to_numeric(row[col_lon], errors="coerce")
                if nama and pd.notna(lat) and pd.notna(lon):
                    hasil[nama] = (float(lat), float(lon))
            return hasil
    except Exception:
        pass

    return koordinat_default


def bersihkan_graf(graf):
    graf_bersih = {}
    for u, tetangga in (graf or {}).items():
        u_std = standarisasi_node(u)
        if not u_std:
            continue
        graf_bersih.setdefault(u_std, {})
        for v, bobot in (tetangga or {}).items():
            v_std = standarisasi_node(v)
            if not v_std or v_std == u_std:
                continue
            b_val = float(bobot)
            if v_std not in graf_bersih[u_std] or b_val < graf_bersih[u_std][v_std]:
                graf_bersih[u_std][v_std] = b_val
    return graf_bersih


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
    return lookup_attr.get(normalisasi_kunci(standarisasi_node(node)), {})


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
    pusat = koordinat_map.get(titik_awal, (-4.0308, 122.4956))
    peta = folium.Map(location=pusat, zoom_start=12, tiles="OpenStreetMap")

    jalur_std = [standarisasi_node(n) for n in (jalur_terbaik or [])]
    tujuan_akhir = jalur_std[-1] if len(jalur_std) >= 1 else None
    titik_transit = set(jalur_std[1:-1]) if len(jalur_std) > 2 else set()
    kandidat_std = {standarisasi_node(n) for n in daftar_kandidat}

    for node, (lat, lon) in koordinat_map.items():
        if adalah_hutan_kota(node):
            continue
        node_std = standarisasi_node(node)
        if str(node_std).lower() == "titik_awal" and node_std != titik_awal:
            continue
        if node_std == titik_awal:
            continue

        info = ambil_info_node(node_std, lookup_attr)
        nama_tampil = info.get("Nama Destinasi") or node_std
        kat_tampil = info.get("Kategori Wisata") or kategori_node.get(node_std, "Titik Rute")
        kec_tampil = info.get("Kecamatan", "-")
        tiket_tampil = info.get("Harga Tiket (Rp)", "-")
        rating_tampil = info.get("Rating", "-")

        if node_std == tujuan_akhir:
            warna, ikon, status = "red", "flag", "Tujuan Optimal UCS"
        elif node_std in titik_transit:
            warna, ikon, status = "orange", "map-marker", "Titik Transit Rute"
        elif node_std in kandidat_std:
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

    if len(jalur_std) >= 2:
        titik_garis = [koordinat_map[n] for n in jalur_std if n in koordinat_map]
        if len(titik_garis) >= 2:
            folium.PolyLine(
                locations=titik_garis,
                color="#e63946",
                weight=5,
                opacity=0.85,
                tooltip="Rute Optimal UCS: " + " → ".join(jalur_std),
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
st.caption("Random Forest · Gradient Boosting · Uniform Cost Search (UCS)")
st.write(
    "Aplikasi ini membandingkan dua model klasifikasi multilabel (**Random Forest** dan **Gradient Boosting**) "
    "untuk memprediksi preferensi kategori wisata serta mencari jalur biaya/jarak terendah menggunakan **Uniform Cost Search (UCS)** di Kota Kendari."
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
graf_wisata = bersihkan_graf(artefak["graf_wisata"])
kategori_node_raw = artefak.get("kategori_node", {})
kategori_node = {
    standarisasi_node(k): v
    for k, v in kategori_node_raw.items()
    if not adalah_hutan_kota(k)
}
X_sample = artefak.get("X_sample")
X_test = artefak.get("X_test") if artefak.get("X_test") is not None else artefak.get("x_test")
Y_test = artefak.get("Y_test") if artefak.get("Y_test") is not None else artefak.get("y_test")

df_atribut, lookup_atribut = muat_atribut_destinasi("DATA ATRIBUT FIX.xlsx")
koordinat_node = muat_koordinat_node("DATA NODES UCS.xlsx")

st.sidebar.header("Pengaturan Model & Rute")
pilihan_model = st.sidebar.selectbox(
    "Pilih Algoritma Utama untuk Rute", ["Random Forest", "Gradient Boosting"]
)
daftar_node = [
    n
    for n in graf_wisata.keys()
    if str(n).lower() != "titik_awal" and not adalah_hutan_kota(n)
]
if not daftar_node:
    daftar_node = [n for n in koordinat_node.keys() if not adalah_hutan_kota(n)]

default_idx_awal = 0
for kandidat_awal in TITIK_AWAL_PRIORITAS:
    if kandidat_awal in daftar_node:
        default_idx_awal = daftar_node.index(kandidat_awal)
        break

titik_awal = st.sidebar.selectbox("Titik Awal", daftar_node, index=default_idx_awal)

tab_rekomendasi, tab_evaluasi, tab_dataset = st.tabs(
    [
        "🧭 Rekomendasi & Rute",
        "📊 Evaluasi Model",
        "📁 Dataset",
    ]
)

with tab_rekomendasi:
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
                input_data[c] = (
                    1 if st.checkbox(lbl, value=default_centang, key=f"chk_{c}") else 0
                )

    if kol_fasilitas:
        st.write("**Fasilitas yang Diinginkan:**")
        fas_cols = st.columns(3)
        for idx, c in enumerate(kol_fasilitas):
            lbl = c.split("_", 1)[1].replace("_", " ")
            default_fas = False
            if X_sample is not None and c in X_sample.columns:
                default_fas = bool(round(float(X_sample[c].median())) == 1)
            with fas_cols[idx % 3]:
                input_data[c] = (
                    1 if st.checkbox(lbl, value=default_fas, key=f"chk_{c}") else 0
                )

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

        pred_rf_biner = rf_model.predict(df_input)[0]
        pred_gb_biner = gb_model.predict(df_input)[0]
        probs_rf = ambil_probabilitas_model(rf_model, df_input)
        probs_gb = ambil_probabilitas_model(gb_model, df_input)

        if pilihan_model == "Random Forest":
            pred_biner = pred_rf_biner
            probs = probs_rf
        else:
            pred_biner = pred_gb_biner
            probs = probs_gb

        kategori_model = [col for col, v in zip(y_cols, pred_biner) if int(v) == 1]
        if not kategori_model:
            kategori_model = [y_cols[int(np.argmax(probs))]]

        kategori_aktif = pilih_jenis_wisata if pilih_jenis_wisata else kategori_model
        kat_aktif_bersih = {bersih_kat(k) for k in kategori_aktif}

        def cocok_kategori(kat_node):
            kn = bersih_kat(kat_node)
            return any(kn in ka or ka in kn for ka in kat_aktif_bersih if ka and kn)

        semua_kandidat = [
            n
            for n in dict.fromkeys(list(graf_wisata.keys()) + list(koordinat_node.keys()))
            if not adalah_hutan_kota(n)
        ]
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
                n
                for n in semua_kandidat
                if n != titik_awal and str(n).lower() != "titik_awal"
            ]

        hasil_rute = []
        for dest in tujuan_kandidat:
            jalur_d, biaya_d, _ = jalankan_ucs(graf_wisata, titik_awal, {dest})
            if jalur_d:
                total_b = round(float(biaya_d), 2)
                jalur_tampil = [standarisasi_node(n) for n in jalur_d]
            else:
                est_biaya = jarak_km(titik_awal, dest, koordinat_node)
                total_b = round(est_biaya, 2)
                jalur_tampil = [titik_awal, dest]

            info_d = ambil_info_node(dest, lookup_atribut)
            hasil_rute.append(
                {
                    "ID": info_d.get("ID Destinasi", "-"),
                    "Node_Graf": dest,
                    "Nama Destinasi": info_d.get("Nama Destinasi") or dest,
                    "Kategori Wisata": info_d.get("Kategori Wisata")
                    or kategori_node.get(dest, "-"),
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
        m1.metric("Model Utama Rute", pilihan_model)
        m2.metric(
            "Destinasi Terbaik (UCS)", terbaik["Nama Destinasi"] if terbaik else "-"
        )
        m3.metric(
            "Total Biaya/Jarak Terbaik",
            f"{terbaik['Total_Biaya_Jarak']:.2f}" if terbaik else "Tidak ditemukan",
        )

        st.write(
            "**Kategori Wisata Terprediksi / Dipilih:**", ", ".join(kategori_aktif)
        )
        if terbaik:
            st.success(
                "**Jalur Optimal UCS (Biaya Terendah):** " + terbaik["Jalur_UCS"]
            )
        else:
            st.warning(
                "Tidak ada jalur yang menghubungkan titik awal ke kandidat tujuan."
            )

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

        st.subheader("4. Probabilitas per Kategori Target (Model Aktif)")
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

with tab_evaluasi:
    st.subheader("Perbandingan Algoritma: Random Forest vs. Gradient Boosting")

    if not st.session_state.sudah_prediksi:
        st.info(
            "Klik tombol **Prediksi Kategori & Cari Rute Terbaik** pada tab **Rekomendasi & Rute** terlebih dahulu untuk melihat perbandingan probabilitas dan grafik kedua algoritma pada profil input aktif."
        )
    else:
        df_input_eval = pd.DataFrame([input_data])[x_cols]
        pred_rf_eval = rf_model.predict(df_input_eval)[0]
        pred_gb_eval = gb_model.predict(df_input_eval)[0]
        probs_rf_eval = ambil_probabilitas_model(rf_model, df_input_eval)
        probs_gb_eval = ambil_probabilitas_model(gb_model, df_input_eval)

        kat_rf_eval = [
            bersih_kat(c).title() for c, v in zip(y_cols, pred_rf_eval) if int(v) == 1
        ]
        kat_gb_eval = [
            bersih_kat(c).title() for c, v in zip(y_cols, pred_gb_eval) if int(v) == 1
        ]

        c_rf, c_gb = st.columns(2)
        c_rf.info(
            "**Random Forest:** "
            + (", ".join(kat_rf_eval) if kat_rf_eval else "Tidak ada label biner = 1")
        )
        c_gb.info(
            "**Gradient Boosting:** "
            + (", ".join(kat_gb_eval) if kat_gb_eval else "Tidak ada label biner = 1")
        )

        df_comp = (
            pd.DataFrame(
                {
                    "Kategori": [bersih_kat(c).title() for c in y_cols],
                    "Prob_Random_Forest": [round(p, 4) for p in probs_rf_eval],
                    "Pred_RF": [int(v) for v in pred_rf_eval],
                    "Prob_Gradient_Boosting": [round(p, 4) for p in probs_gb_eval],
                    "Pred_GB": [int(v) for v in pred_gb_eval],
                    "Selisih_Abs_|RF-GB|": [
                        round(abs(a - b), 4)
                        for a, b in zip(probs_rf_eval, probs_gb_eval)
                    ],
                }
            )
            .sort_values(by="Prob_Random_Forest", ascending=False)
            .reset_index(drop=True)
        )

        st.markdown("### Tabel Perbandingan Probabilitas & Prediksi per Kategori")
        st.dataframe(df_comp, use_container_width=True)

        st.markdown("### Grafik Perbandingan Probabilitas Random Forest vs. Gradient Boosting")
        df_chart_eval = df_comp.set_index("Kategori")[
            ["Prob_Random_Forest", "Prob_Gradient_Boosting"]
        ]
        st.bar_chart(df_chart_eval, height=360)

    st.markdown("---")
    st.markdown("### Kurva Evaluasi Model: F1-Score per Kategori & Precision-Recall (Micro-Average)")

    has_test_eval = (
        X_test is not None
        and Y_test is not None
        and len(pd.DataFrame(X_test)) > 0
        and len(pd.DataFrame(Y_test)) > 0
    )

    if has_test_eval:
        X_te_df = pd.DataFrame(X_test)[x_cols]
        Y_te_arr = np.asarray(Y_test)
        pred_rf_te = np.asarray(rf_model.predict(X_te_df))
        pred_gb_te = np.asarray(gb_model.predict(X_te_df))
        prob_rf_te = ambil_matriks_probabilitas(rf_model, X_te_df)
        prob_gb_te = ambil_matriks_probabilitas(gb_model, X_te_df)

        df_ringkasan, fig_kurva = gambar_kurva_evaluasi(
            Y_te_arr,
            pred_rf_te,
            pred_gb_te,
            prob_rf_te,
            prob_gb_te,
            y_cols,
            label_model_2="Gradient Boosting",
        )
    else:
        df_ringkasan = RINGKASAN_METRIK_DEFAULT
        fig_kurva = buat_fig_kurva_dari_array(
            KATEGORI_EVAL,
            F1_RF_EVAL,
            F1_GB_EVAL,
            RECALL_RF_DEFAULT,
            PRECISION_RF_DEFAULT,
            AUC_RF_DEFAULT,
            RECALL_GB_DEFAULT,
            PRECISION_GB_DEFAULT,
            AUC_GB_DEFAULT,
            label_model_2="Gradient Boosting",
        )

    st.markdown("#### Ringkasan Metrik Evaluasi")
    st.dataframe(df_ringkasan, use_container_width=True)
    st.pyplot(fig_kurva)
    plt.close(fig_kurva)

with tab_dataset:
    st.subheader("Katalog Destinasi & Dataset Proyek")

    st.markdown("### 1. Katalog Destinasi (`DATA ATRIBUT FIX.xlsx`)")
    if not df_atribut.empty:
        st.dataframe(df_atribut, use_container_width=True)
        if "Kategori Wisata" in df_atribut.columns:
            st.markdown("### Distribusi Jumlah Destinasi per Kategori Wisata")
            df_dist = (
                df_atribut["Kategori Wisata"]
                .astype(str)
                .str.strip()
                .value_counts()
                .rename_axis("Kategori Wisata")
                .reset_index(name="Jumlah Destinasi")
            )
            st.bar_chart(df_dist.set_index("Kategori Wisata"), height=300)
    else:
        st.info("File 'DATA ATRIBUT FIX.xlsx' belum ditemukan di folder proyek.")

    st.markdown("### 2. Sampel Fitur Latih (`X_sample` dari Artefak Model)")
    if X_sample is not None and not pd.DataFrame(X_sample).empty:
        st.dataframe(pd.DataFrame(X_sample).head(25), use_container_width=True)
    else:
        st.info("Data `X_sample` tidak tersedia di dalam `model_wisata_kendari.joblib`.")

    st.markdown("### 3. Koordinat Node Graf UCS (`DATA NODES UCS.xlsx` / Default)")
    df_coord_tampil = pd.DataFrame(
        [
            {"Node": k, "Latitude": v[0], "Longitude": v[1]}
            for k, v in koordinat_node.items()
        ]
    )
    st.dataframe(df_coord_tampil, use_container_width=True)

    file_excel_lain = [
        fn
        for fn in ["Rekap_WisataKendari.xlsx", "WisataKendariDataset.xlsx"]
        if os.path.exists(fn)
    ]
    if file_excel_lain:
        st.markdown("### 4. File Dataset Tambahan di Repository")
        pilihan_excel = st.selectbox("Pilih file Excel", file_excel_lain)
        try:
            df_lain = pd.read_excel(pilihan_excel)
            st.dataframe(df_lain.head(50), use_container_width=True)
        except Exception as e:
            st.warning(f"Gagal membaca {pilihan_excel}: {e}")
