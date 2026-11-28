"""
Dashboard Streamlit - Klasifikasi Suara Pintu sebagai Sensor Keamanan Virtual
Matematika 3 - D4 Teknik Elektronika

Pipeline : Unggah/pilih audio -> validasi format & sampling -> segmentasi frame
           -> STFT + MFCC + fitur statistik -> (seleksi fitur) -> klasifikasi
           -> visualisasi, status kejadian pintu, histori, laporan.

Jalankan : streamlit run app.py
Dataset  : ESC-50  (https://github.com/karolpiczak/ESC-50)
           Folder harus berisi  audio/*.wav  dan  meta/esc50.csv
"""
from __future__ import annotations

import datetime as dt
import html
import io
import os
from pathlib import Path

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# --------------------------------------------------------------------------
# Konstanta
# --------------------------------------------------------------------------
SR = 22050                      # sampling rate kerja (resample dari 44.1 kHz ESC-50)
MAX_SEC = 30                    # batas durasi audio unggahan
HISTORY_FILE = Path("histori_pengujian.csv")
MODEL_FILE = Path("model_suara_pintu.joblib")
SAMPLE_DIR = Path("contoh")
# LOCAL_MODE=1 (diset jalankan.bat): histori & model disimpan ke disk.
# Di server publik (tanpa LOCAL_MODE) histori hanya per-pengunjung dan model tidak ditimpa.
# Dianggap lokal bila LOCAL_MODE=1 ATAU folder ESC-50-master ada di sebelah app.py
LOCAL_MODE = os.environ.get("LOCAL_MODE") == "1" or Path("ESC-50-master/meta/esc50.csv").exists()
MODELS = ["Logistic Regression", "SVM (RBF)", "k-NN", "Random Forest"]

ALIAS = {
    "door_wood_knock": "ketukan_pintu",
    "door_wood_creaks": "derit_pintu",
    "glass_breaking": "kaca_pecah",
}
DEFAULT_TARGET = list(ALIAS.keys())
DEFAULT_OTHER = ["footsteps", "keyboard_typing", "mouse_click", "clapping",
                 "dog", "rain", "clock_tick", "vacuum_cleaner"]

# label -> (status kejadian, tingkat, notifikasi ON?, sirene ON?)
STATUS = {
    "ketukan_pintu": ("Ada yang mengetuk pintu!", "warning", True, False),
    "derit_pintu": ("Pintu berderit, mungkin dibuka", "warning", True, False),
    "kaca_pecah": ("Kaca pecah! ALARM", "error", True, True),
    "lainnya": ("Aman, tidak ada kejadian pintu", "success", False, False),
}
EMO = {"ketukan_pintu": "😼", "derit_pintu": "🙀", "kaca_pecah": "😾", "lainnya": "😺", "senyap": "😴"}
DISCLAIMER = ("Prototipe indikatif, bukan sertifikasi alat. Aktuator pada dashboard ini hanya simulasi "
              "(tidak terhubung ke perangkat fisik). Label dataset dipakai untuk evaluasi; "
              "masukan utama sistem hanya sinyal suara.")

st.set_page_config(page_title="Sensor Keamanan Virtual - Suara Pintu", page_icon="🚪", layout="wide")

# --------------------------------------------------------------------------
# Tema "lucu": garis tebal, bayangan offset, warna pastel
# --------------------------------------------------------------------------
COL = dict(INK="#2B2340", PINK="#F78FB3", BLUE="#7EC8F0", YELLOW="#FFD93D", PURPLE="#C9B8FF",
           GREEN="#5EE0A0", CREAM="#FBFBF6", BG="#EEF3C8")
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
  font-family: 'Fredoka', 'Nunito', 'Segoe UI', sans-serif;
}
.stApp { background-color:%BG%; background-image:radial-gradient(%INK%22 1.5px, transparent 1.5px);
  background-size:22px 22px; color:%INK%; }
[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:2.2rem; max-width:1200px; }
h1,h2,h3,h4 { color:%INK%; font-weight:700 !important; }
[data-testid="stSidebar"] { background:%PURPLE%; border-right:4px solid %INK%; }
.stButton button, .stDownloadButton button { background:%YELLOW%; color:%INK%; border:3px solid %INK%;
  border-radius:14px; font-weight:600; box-shadow:4px 4px 0 %INK%; padding:.5rem 1rem;
  transition:transform .08s, box-shadow .08s; }
.stButton button:hover, .stDownloadButton button:hover { background:%YELLOW%; color:%INK%; border-color:%INK%;
  transform:translate(-1px,-1px); box-shadow:6px 6px 0 %INK%; }
.stButton button:active, .stDownloadButton button:active { transform:translate(3px,3px); box-shadow:1px 1px 0 %INK%; }
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] { background:%GREEN%; }
.stButton button[kind="primary"]:hover, .stButton button[data-testid="stBaseButton-primary"]:hover { background:%GREEN%; }
[data-baseweb="tab-list"] { gap:10px; flex-wrap:wrap; border-bottom:none; padding:4px 4px 10px; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display:none; }
button[data-baseweb="tab"] { background:%CREAM%; border:3px solid %INK%; border-radius:999px; padding:.3rem 1rem;
  box-shadow:3px 3px 0 %INK%; height:auto; }
button[data-baseweb="tab"][aria-selected="true"] { background:%PINK%; }
button[data-baseweb="tab"] p { font-weight:600; color:%INK%; }
[data-testid="stMetric"] { background:%CREAM%; border:3px solid %INK%; border-radius:16px; padding:.8rem 1rem;
  box-shadow:4px 4px 0 %INK%; }
[data-testid="stAlert"] { border:3px solid %INK%; border-radius:14px; box-shadow:4px 4px 0 %INK%; }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] { border:3px solid %INK% !important;
  border-radius:12px !important; background:%CREAM%; }
[data-testid="stFileUploaderDropzone"] { background:%CREAM%; border:3px dashed %INK%; border-radius:16px; }
[data-testid="stExpander"] { border:3px solid %INK%; border-radius:16px; background:%CREAM%; box-shadow:4px 4px 0 %INK%; }
[data-testid="stExpander"] details { border:none; }
[data-testid="stDataFrame"] { border:3px solid %INK%; border-radius:14px; overflow:hidden; box-shadow:4px 4px 0 %INK%; }
[data-testid="stImage"] img { border:3px solid %INK%; border-radius:16px; box-shadow:4px 4px 0 %INK%; background:%CREAM%; }
.sticker { display:inline-block; padding:.3rem 1rem; border:3px solid %INK%; border-radius:14px; font-weight:700;
  box-shadow:4px 4px 0 %INK%; transform:rotate(-1.5deg); margin-bottom:.8rem; }
.pink { background:%PINK%; } .yellow { background:%YELLOW%; } .blue { background:%BLUE%; }
.purple { background:%PURPLE%; } .green { background:%GREEN%; }
.hero { display:flex; gap:1.2rem; align-items:center; background:%BLUE%; border:4px solid %INK%; border-radius:26px;
  padding:1.1rem 1.3rem; box-shadow:7px 7px 0 %INK%; margin-bottom:1.2rem; }
.avatar { flex:0 0 96px; height:96px; border-radius:50%; background:%CREAM%; border:4px solid %INK%; display:flex;
  align-items:center; justify-content:center; font-size:3rem; box-shadow:3px 3px 0 %INK%; }
.bubble { flex:1; background:%YELLOW%; border:4px solid %INK%; border-radius:20px; padding:.7rem 1.1rem;
  transform:rotate(-.6deg); }
.bubble small { display:block; font-size:.8rem; opacity:.75; }
.bubble b { display:block; font-size:1.5rem; line-height:1.2; }
.bubble span { font-size:.8rem; opacity:.7; }
.tiles { display:flex; gap:1rem; flex-wrap:wrap; margin-bottom:1.2rem; }
.tile { flex:1; min-width:180px; border:4px solid %INK%; border-radius:20px; padding:.7rem 1.1rem;
  box-shadow:5px 5px 0 %INK%; }
.tile b { font-size:1.9rem; margin-right:.5rem; }
.status { border:4px solid %INK%; border-radius:22px; padding:1rem 1.3rem; box-shadow:6px 6px 0 %INK%;
  display:flex; gap:1rem; align-items:center; margin:.6rem 0 1rem; }
.status .emo { font-size:2.6rem; }
.status b { font-size:1.4rem; display:block; }
.chip { display:inline-block; border:3px solid %INK%; border-radius:999px; padding:.05rem .7rem; background:%CREAM%;
  margin:.4rem .4rem 0 0; font-weight:600; font-size:.85rem; }
@media (max-width:640px) { .hero { flex-direction:column; text-align:center; } }
@media (prefers-reduced-motion: reduce) { * { transition:none !important; } }
</style>
"""
for _k, _v in COL.items():
    CSS = CSS.replace(f"%{_k}%", _v)
st.markdown(CSS, unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor": COL["CREAM"], "axes.facecolor": "#FFFFFF", "axes.edgecolor": COL["INK"],
    "axes.linewidth": 2, "axes.labelcolor": COL["INK"], "text.color": COL["INK"],
    "xtick.color": COL["INK"], "ytick.color": COL["INK"],
    "axes.prop_cycle": plt.cycler(color=["#F2709C", "#4FB0E5", "#F5B700", "#8E6CEF", "#2FC585"]),
})


def status_card(emo, title, level, sub, chips):
    color = {"success": COL["GREEN"], "warning": COL["YELLOW"], "error": COL["PINK"], "info": COL["BLUE"]}[level]
    ch = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)
    st.markdown(f'<div class="status" style="background:{color}"><div class="emo">{emo}</div><div>'
                f'<b>{html.escape(title)}</b><span>{html.escape(sub)}</span><div>{ch}</div></div></div>',
                unsafe_allow_html=True)


def render_hero(ph):
    last = st.session_state.get("last")
    hist = st.session_state.history
    if last is None and hist:
        r = hist[-1]
        last = dict(emo=EMO.get(str(r.get("prediksi")), "🐱"), title=str(r.get("status")),
                    sub=f"{r.get('file')} | {r.get('waktu')}")
    if last is None:
        last = dict(emo="🐱", title="Belum ada deteksi. Latih model, lalu uji audio ya!", sub="menunggu suara pintu")
    b = st.session_state.model
    frames = (b["n_train"] + b["n_test"]) if b else 0
    acc = f"{b['acc']:.0%}" if b else "-"
    e = html.escape
    ph.markdown(
        '<div class="sticker pink">🐾 Sensor Keamanan Virtual | Klasifikasi Suara Pintu</div>'
        f'<div class="hero"><div class="avatar">{last["emo"]}</div><div class="bubble"><small>Deteksi terakhir</small>'
        f'<b>{e(last["title"])}</b><span>{e(last["sub"])}</span></div></div>'
        '<div class="tiles">'
        f'<div class="tile purple"><b>{frames}</b>frame data</div>'
        f'<div class="tile green"><b>{len(hist)}</b>kejadian tercatat</div>'
        f'<div class="tile pink"><b>{acc}</b>akurasi uji</div></div>',
        unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Fitur audio (STFT -> Mel -> MFCC + statistik spektral)
# --------------------------------------------------------------------------
def feature_names(n_mfcc: int) -> list[str]:
    names = [f"mfcc{i + 1}_mean" for i in range(n_mfcc)]
    names += [f"mfcc{i + 1}_std" for i in range(n_mfcc)]
    names += [f"dmfcc{i + 1}_mean" for i in range(n_mfcc)]
    for s in ["centroid", "bandwidth", "rolloff", "flatness", "zcr", "rms"]:
        names += [f"{s}_mean", f"{s}_std"]
    return names


def extract_features(seg: np.ndarray, sr: int, n_mfcc: int, n_fft: int, hop: int) -> np.ndarray:
    S = np.abs(librosa.stft(seg, n_fft=n_fft, hop_length=hop))              # STFT
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=40)         # filterbank Mel
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=n_mfcc)   # DCT -> MFCC
    delta = librosa.feature.delta(mfcc, width=5, mode="nearest")
    stats = [
        librosa.feature.spectral_centroid(S=S, sr=sr),
        librosa.feature.spectral_bandwidth(S=S, sr=sr),
        librosa.feature.spectral_rolloff(S=S, sr=sr),
        librosa.feature.spectral_flatness(S=S),
        librosa.feature.zero_crossing_rate(seg, frame_length=n_fft, hop_length=hop),
        librosa.feature.rms(S=S, frame_length=n_fft),
    ]
    vec = [mfcc.mean(1), mfcc.std(1), delta.mean(1)]
    vec.append(np.array([v for m in stats for v in (m.mean(), m.std())]))
    return np.concatenate(vec)


def segment_signal(sig: np.ndarray, sr: int, win_s: float, hop_s: float, gate: float):
    """Potong sinyal jadi frame berurutan; frame 'aktif' bila RMS >= gate * RMS maksimum."""
    w, h = int(win_s * sr), int(hop_s * sr)
    peak = np.max(np.abs(sig)) if len(sig) else 0.0
    if peak > 0:
        sig = sig / peak  # normalisasi puncak: kurangi pengaruh volume/gain perekam yang berbeda
    if len(sig) < w:
        sig = np.pad(sig, (0, w - len(sig)))
    starts = np.arange(0, len(sig) - w + 1, h)
    segs = [sig[s:s + w] for s in starts]
    rms = np.array([np.sqrt(np.mean(s ** 2)) for s in segs])
    keep = rms >= gate * rms.max() if rms.max() > 0 else np.zeros(len(segs), bool)
    return segs, starts, rms, keep


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_meta(root: str):
    p = Path(root) / "meta" / "esc50.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner="Mengekstrak fitur ESC-50 ...")
def esc_features(root, mapping, sr, win_s, hop_s, gate, n_mfcc, n_fft, hop):
    meta = load_meta(root)
    mp = dict(mapping)
    X, y, fold, src = [], [], [], []
    for _, r in meta[meta["category"].isin(mp)].iterrows():
        sig, _ = librosa.load(Path(root) / "audio" / r["filename"], sr=sr, mono=True)
        segs, _, _, keep = segment_signal(sig, sr, win_s, hop_s, gate)
        for i in np.where(keep)[0]:
            X.append(extract_features(segs[i], sr, n_mfcc, n_fft, hop))
            y.append(mp[r["category"]])
            fold.append(int(r["fold"]))
            src.append(r["filename"])
    return np.array(X), np.array(y), np.array(fold), np.array(src)


@st.cache_data(show_spinner=False)
def own_item_features(data, label, fold, sr, win_s, hop_s, gate, n_mfcc, n_fft, hop):
    sig, _ = librosa.load(io.BytesIO(data), sr=sr, mono=True, duration=MAX_SEC)
    segs, _, _, keep = segment_signal(sig, sr, win_s, hop_s, gate)
    X = [extract_features(segs[i], sr, n_mfcc, n_fft, hop) for i in np.where(keep)[0]]
    return np.array(X), [label] * len(X), [fold] * len(X)


def get_dataset(cfg: dict):
    p = (cfg["sr"], cfg["win_s"], cfg["hop_s"], cfg["gate"], cfg["n_mfcc"], cfg["n_fft"], cfg["hop"])
    Xs, ys, fs, ss = [], [], [], []
    if load_meta(cfg["root"]) is not None and cfg["mapping"]:
        X, y, f, s = esc_features(cfg["root"], cfg["mapping"], *p)
        if len(X):
            Xs.append(X); ys += list(y); fs += list(f); ss += list(s)
    for i, item in enumerate(st.session_state.own):
        X, y, f = own_item_features(item["data"], item["label"], i % 5 + 1, *p)
        if len(X):
            Xs.append(X); ys += y; fs += f; ss += [item["name"]] * len(X)
    if not Xs:
        return np.empty((0, 0)), np.array([]), np.array([]), np.array([])
    return np.vstack(Xs), np.array(ys), np.array(fs), np.array(ss)


# --------------------------------------------------------------------------
# Model & evaluasi
# --------------------------------------------------------------------------
def build_model(name: str, C: float, k: int, n_feat: int) -> Pipeline:
    steps = [("scaler", StandardScaler())]
    if k and k < n_feat:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    if name == "Logistic Regression":
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    elif name == "SVM (RBF)":
        clf = SVC(C=C, kernel="rbf", probability=True, class_weight="balanced", random_state=0)
    elif name == "k-NN":
        clf = KNeighborsClassifier(n_neighbors=5)
    else:
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0)
    return Pipeline(steps + [("clf", clf)])


def evaluate(X, y, fold, test_fold, name, C, k):
    te = fold == test_fold
    tr = ~te
    if te.sum() == 0 or tr.sum() == 0 or len(set(y[tr])) < 2:
        return None
    pipe = build_model(name, C, k, X.shape[1]).fit(X[tr], y[tr])
    pred = pipe.predict(X[te])
    classes = list(pipe.named_steps["clf"].classes_)
    fs = np.nan_to_num(f_classif(X[tr], y[tr])[0])
    return dict(
        pipe=pipe, classes=classes, y_test=y[te], y_pred=pred,
        acc=accuracy_score(y[te], pred), f1=f1_score(y[te], pred, average="macro", zero_division=0),
        cm=confusion_matrix(y[te], pred, labels=classes),
        report=pd.DataFrame(classification_report(y[te], pred, output_dict=True, zero_division=0)).T,
        fscores=fs, n_train=int(tr.sum()), n_test=int(te.sum()),
    )


# --------------------------------------------------------------------------
# Validasi & prediksi audio
# --------------------------------------------------------------------------
def validate_audio(name: str, data: bytes):
    errors, warns, info = [], [], {}
    if not name.lower().endswith(".wav"):
        errors.append("Format harus .wav")
    try:
        i = sf.info(io.BytesIO(data))
        info = dict(sr=i.samplerate, ch=i.channels, dur=i.duration, subtype=i.subtype)
        if i.duration < 0.5:
            errors.append("Durasi < 0,5 detik, terlalu pendek.")
        if i.duration > MAX_SEC:
            warns.append(f"Durasi {i.duration:.1f} s > {MAX_SEC} s; hanya {MAX_SEC} s pertama dipakai.")
        if i.samplerate < 8000:
            warns.append("Sampling rate < 8 kHz; informasi frekuensi tinggi hilang.")
        if i.channels > 1:
            warns.append(f"{i.channels} kanal; dikonversi ke mono.")
        if i.samplerate != SR:
            warns.append(f"Di-resample dari {i.samplerate} Hz ke {SR} Hz.")
    except Exception as e:  # noqa: BLE001
        errors.append(f"File tidak dapat dibaca: {e}")
    return errors, warns, info


def predict_audio(sig: np.ndarray, bundle: dict, conf_thr: float) -> dict:
    c = bundle["cfg"]
    segs, starts, rms, keep = segment_signal(sig, SR, c["win_s"], c["hop_s"], c["gate"])
    classes = bundle["classes"]
    probs = np.full((len(segs), len(classes)), np.nan)
    if keep.any():
        X = np.array([extract_features(segs[i], SR, c["n_mfcc"], c["n_fft"], c["hop"]) for i in np.where(keep)[0]])
        probs[keep] = bundle["pipe"].predict_proba(X)
    res = dict(starts=starts, rms=rms, keep=keep, probs=probs, classes=classes)
    if keep.any():
        mean_p = np.nanmean(probs[keep], axis=0)
        j = int(np.argmax(mean_p))
        res.update(mean_p=mean_p, label=classes[j], conf=float(mean_p[j]))
        res["uncertain"] = res["conf"] < conf_thr
    else:
        res.update(mean_p=None, label="senyap", conf=0.0, uncertain=False)
    return res


# --------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------
def plot_waveform(sig, starts, win_s, keep):
    t = np.arange(len(sig)) / SR
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(t, sig, lw=0.6, color="#8E6CEF")
    for s, k in zip(starts, keep):
        if k:
            ax.axvspan(s / SR, s / SR + win_s, color="#2FC585", alpha=0.18)
    ax.set(xlabel="Waktu (s)", ylabel="Amplitudo", title="Waveform (area hijau = frame aktif)")
    fig.tight_layout()
    return fig


def plot_spectrum(sig):
    x = sig * np.hanning(len(sig))
    F = np.abs(np.fft.rfft(x))
    f = np.fft.rfftfreq(len(x), 1 / SR)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(f, 20 * np.log10(F / (F.max() + 1e-12) + 1e-9), lw=0.7, color="#F2709C")
    ax.set(xlabel="Frekuensi (Hz)", ylabel="Magnitudo (dB)", title="Spektrum FFT (jendela Hann)", ylim=(-90, 3))
    fig.tight_layout()
    return fig


def plot_spectrogram(sig, n_fft, hop):
    D = librosa.amplitude_to_db(np.abs(librosa.stft(sig, n_fft=n_fft, hop_length=hop)), ref=np.max)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    img = librosa.display.specshow(D, sr=SR, hop_length=hop, x_axis="time", y_axis="log", ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Spektrogram STFT")
    fig.tight_layout()
    return fig


def plot_mfcc(sig, n_fft, hop, n_mfcc):
    S = np.abs(librosa.stft(sig, n_fft=n_fft, hop_length=hop))
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=SR, n_mels=40)
    m = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=n_mfcc)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    img = librosa.display.specshow(m, sr=SR, hop_length=hop, x_axis="time", ax=ax, cmap="coolwarm")
    fig.colorbar(img, ax=ax)
    ax.set(ylabel="Koefisien MFCC", title="MFCC")
    fig.tight_layout()
    return fig


def plot_cm(cm, classes, normalize):
    M = cm.astype(float)
    if normalize:
        M = M / np.maximum(M.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(M, cmap="Purples")
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes, yticklabels=classes,
           xlabel="Prediksi", ylabel="Aktual", title="Confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{M[i, j]:.2f}" if normalize else int(M[i, j]), ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def plot_timeline(res):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    t = (res["starts"] + 0) / SR
    for j, c in enumerate(res["classes"]):
        ax.plot(t, res["probs"][:, j], marker="o", ms=4, lw=1.2, label=c)
    ax.set(xlabel="Awal frame (s)", ylabel="Probabilitas", ylim=(-0.02, 1.02), title="Probabilitas per frame")
    ax.legend(ncol=len(res["classes"]), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Histori & laporan
# --------------------------------------------------------------------------
def load_history() -> list[dict]:
    if LOCAL_MODE and HISTORY_FILE.exists():
        try:
            return pd.read_csv(HISTORY_FILE).to_dict("records")
        except Exception:  # noqa: BLE001
            return []
    return []


def save_history():
    if LOCAL_MODE:
        pd.DataFrame(st.session_state.history).to_csv(HISTORY_FILE, index=False)


def df_md(df: pd.DataFrame, index=True) -> str:
    d = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    rows = "".join("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |\n"
                   for r in d.values)
    return head + rows


def build_report(b: dict | None) -> str:
    out = ["# Laporan Pengujian - Klasifikasi Suara Pintu sebagai Sensor Keamanan Virtual\n",
           "Matematika 3 - D4 Teknik Elektronika\n",
           f"Dibuat: {dt.datetime.now():%Y-%m-%d %H:%M}\n"]
    if b:
        c = b["cfg"]
        out.append("## 1. Konfigurasi\n")
        out.append(f"- Model: {b['name']} (C={b['C']}, seleksi fitur k={b['k'] or 'semua'}), fold uji = {b['test_fold']}\n"
                   f"- Sampling: {SR} Hz; frame {c['win_s']} s, hop {c['hop_s']} s, gerbang energi {c['gate']}\n"
                   f"- STFT: n_fft={c['n_fft']}, hop={c['hop']}; MFCC: {c['n_mfcc']} koefisien\n"
                   f"- Kelas: {', '.join(b['classes'])}\n"
                   f"- Data latih/uji (frame): {b['n_train']} / {b['n_test']}\n")
        out.append(f"## 2. Hasil Evaluasi\n\nAkurasi = {b['acc']:.3f}; F1 macro = {b['f1']:.3f}\n")
        out.append("### Laporan per kelas\n\n" + df_md(b["report"].round(3)))
        out.append("\n### Confusion matrix (baris = aktual, kolom = prediksi)\n\n"
                   + df_md(pd.DataFrame(b["cm"], index=b["classes"], columns=b["classes"])))
    if st.session_state.experiments:
        out.append("\n## 3. Perbandingan Model / Parameter\n")
        for k, v in st.session_state.experiments.items():
            out.append(f"\n### {k}\n\n" + df_md(v, index=False))
    if st.session_state.history:
        out.append("\n## 4. Histori Pengujian\n\n" + df_md(pd.DataFrame(st.session_state.history), index=False))
    out.append(f"\n## Catatan\n\n{DISCLAIMER}\n")
    return "\n".join(out)


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
for key, default in [("own", []), ("model", None), ("experiments", {}), ("history", load_history())]:
    if key not in st.session_state:
        st.session_state[key] = default

if st.session_state.model is None and MODEL_FILE.exists():
    try:
        st.session_state.model = joblib.load(MODEL_FILE)
    except Exception:  # noqa: BLE001
        st.session_state.model = None

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sticker yellow">🐱 Satpam Pintu</div>', unsafe_allow_html=True)
    st.caption("Klasifikasi suara pintu | Matematika 3")

    st.subheader("Dataset")
    root = st.text_input("Folder ESC-50", value="ESC-50-master",
                         help="Harus berisi folder audio/ dan meta/esc50.csv")
    meta = load_meta(root)
    if meta is None:
        st.warning("ESC-50 tidak ditemukan. Unduh dari github.com/karolpiczak/ESC-50, atau pakai rekaman mandiri.")
        cats = DEFAULT_TARGET + DEFAULT_OTHER
    else:
        cats = sorted(meta["category"].unique())
        miss = [c for c in DEFAULT_TARGET if c not in cats]
        if miss:
            st.error(f"Kelas tidak ada di dataset: {miss}")
    target = st.multiselect("Kelas target (pintu / keamanan)", cats, [c for c in DEFAULT_TARGET if c in cats])
    others = st.multiselect("Kelas pembanding (digabung jadi 'lainnya')", [c for c in cats if c not in target],
                            [c for c in DEFAULT_OTHER if c in cats and c not in target])

    st.subheader("Preprocessing & fitur")
    win_s = st.slider("Panjang frame (s)", 0.5, 2.0, 1.0, 0.25)
    hop_s = st.slider("Hop frame (s)", 0.25, 1.0, 0.5, 0.25)
    gate = st.slider("Gerbang energi frame", 0.0, 0.8, 0.2, 0.05,
                     help="Frame dengan RMS < gerbang x RMS maksimum dianggap senyap.")
    n_fft = st.select_slider("n_fft (STFT)", [512, 1024, 2048, 4096], 2048)
    hop = st.select_slider("Hop STFT (sampel)", [128, 256, 512, 1024], 512)
    n_mfcc = st.slider("Jumlah koefisien MFCC", 8, 40, 20)
    conf_thr = st.slider("Ambang keyakinan prediksi", 0.3, 0.95, 0.6, 0.05)

    mapping = {c: ALIAS.get(c, c) for c in target}
    mapping.update({c: "lainnya" for c in others})
    cfg = dict(root=root, mapping=tuple(sorted(mapping.items())), sr=SR, win_s=win_s, hop_s=hop_s,
               gate=gate, n_fft=n_fft, hop=hop, n_mfcc=n_mfcc)
    labels = sorted(set(mapping.values()) | {"lainnya"})
    st.divider()
    st.caption(DISCLAIMER)

# --------------------------------------------------------------------------
# Tab
# --------------------------------------------------------------------------
hero_ph = st.empty()
st.caption("STFT + MFCC + Logistic Regression | status kejadian pintu ditampilkan sebagai aktuator virtual (simulasi)")
tab_data, tab_test, tab_eval, tab_exp, tab_hist = st.tabs(
    ["🎒 Data & Latih", "🐾 Uji Audio", "📊 Evaluasi", "🧪 Eksperimen", "📒 Histori & Laporan"])

# ---- 1. Data & Latih -------------------------------------------------------
with tab_data:
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Rekaman mandiri (opsional)")
        st.caption("Tambahkan rekaman sendiri bila kelas target kurang. Rekaman dibagi ke fold 1-5 secara bergilir.")
        ups = st.file_uploader("Unggah WAV", type=["wav"], accept_multiple_files=True, key="own_up")
        if ups:
            df_up = pd.DataFrame({"file": [u.name for u in ups], "label": ["lainnya"] * len(ups)})
            ed = st.data_editor(df_up, hide_index=True, disabled=["file"], key="own_editor",
                                column_config={"label": st.column_config.SelectboxColumn(
                                    "label", options=labels, required=True)})
            if st.button("Tambahkan ke dataset"):
                for u, lab in zip(ups, ed["label"]):
                    st.session_state.own.append(dict(name=u.name, data=u.getvalue(), label=lab))
                st.rerun()
        if st.session_state.own:
            st.write(f"{len(st.session_state.own)} rekaman mandiri terdaftar.")
            st.dataframe(pd.DataFrame([{"file": o["name"], "label": o["label"]} for o in st.session_state.own]),
                         hide_index=True, height=150)
            if st.button("Hapus semua rekaman mandiri"):
                st.session_state.own = []
                st.rerun()
    with c2:
        st.subheader("Pengaturan model")
        model_name = st.selectbox("Model", MODELS, key="sel_model")
        C = st.select_slider("Parameter C (regularisasi)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], 1.0, key="sel_C")
        k = st.number_input("Seleksi fitur: jumlah fitur terbaik (0 = semua)", 0, 200, 0, key="sel_k")
        test_fold = st.selectbox("Fold uji (ESC-50 memiliki 5 fold)", [1, 2, 3, 4, 5], 4, key="sel_test_fold")
        st.caption("Pembagian per fold mencegah kebocoran data: klip dari sumber rekaman yang sama "
                   "tidak muncul sekaligus di data latih dan uji.")

    st.divider()
    if st.button("🚀 Ekstrak fitur & latih model", type="primary"):
        X, y, fold, src = get_dataset(cfg)
        if len(X) == 0:
            st.error("Belum ada data. Periksa folder ESC-50, pilihan kelas, atau tambah rekaman mandiri.")
        else:
            res = evaluate(X, y, fold, test_fold, model_name, C, int(k))
            if res is None:
                st.error("Pembagian latih/uji tidak valid (fold uji kosong atau kelas latih < 2). Ganti fold uji.")
            else:
                res.update(name=model_name, C=C, k=int(k), test_fold=test_fold, cfg=dict(cfg),
                           names=feature_names(n_mfcc), trained=dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
                st.session_state.model = res
                if LOCAL_MODE:
                    try:
                        joblib.dump(res, MODEL_FILE)
                        st.info(f"📁 Model tersimpan di: {MODEL_FILE.resolve()}")
                    except Exception as e:  # noqa: BLE001
                        st.warning(f"Model gagal disimpan otomatis ({e}). Unduh lewat tab Evaluasi.")
                st.session_state.dataset_summary = pd.crosstab(pd.Series(y, name="label"),
                                                               pd.Series(fold, name="fold"))
                st.success(f"Model terlatih. Akurasi uji {res['acc']:.3f} | F1 macro {res['f1']:.3f}")
    if "dataset_summary" in st.session_state:
        st.subheader("Jumlah frame per kelas dan fold")
        st.dataframe(st.session_state.dataset_summary, use_container_width=True)

# ---- 2. Uji Audio ----------------------------------------------------------
with tab_test:
    b = st.session_state.model
    if b is None:
        st.info("Model belum tersedia. Latih dulu di tab 'Data & Latih' (perlu dataset ESC-50 di komputer ini).")
    else:
        src_mode = st.radio("Sumber audio", ["Unggah WAV", "Contoh dari ESC-50"], horizontal=True)
        name, data = None, None
        if src_mode == "Unggah WAV":
            up = st.file_uploader("Pilih file WAV", type=["wav"], key="test_up")
            if up:
                name, data = up.name, up.getvalue()
        else:
            samples = sorted(SAMPLE_DIR.glob("*.wav")) if SAMPLE_DIR.exists() else []
            if meta is not None:
                sub = meta[meta["category"].isin(dict(cfg["mapping"]))]
                pick = st.selectbox("Klip", sub["filename"], format_func=lambda f: f"{sub.set_index('filename').loc[f, 'category']} - {f}")
                name = pick
                data = (Path(root) / "audio" / pick).read_bytes()
            elif samples:
                pick = st.selectbox("Klip contoh", samples, format_func=lambda p: p.name.replace("__", " - "))
                name = pick.name
                data = pick.read_bytes()
            else:
                st.warning("Klip contoh tidak tersedia. Unggah file WAV sendiri.")

        if data is not None:
            errors, warns, info = validate_audio(name, data)
            for e in errors:
                st.error(e)
            for w in warns:
                st.warning(w)
            if not errors:
                sig, _ = librosa.load(io.BytesIO(data), sr=SR, mono=True, duration=MAX_SEC)
                st.audio(data, format="audio/wav")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Sampling asli", f"{info['sr']} Hz")
                m2.metric("Durasi", f"{info['dur']:.2f} s")
                m3.metric("Resolusi bit", info["subtype"])
                m4.metric("Nyquist (kerja)", f"{SR // 2} Hz")
                bc = b["cfg"]
                st.caption(f"Resolusi frekuensi STFT = Fs/N = {SR / bc['n_fft']:.1f} Hz | "
                           f"resolusi waktu = hop/Fs = {1000 * bc['hop'] / SR:.1f} ms")

                res = predict_audio(sig, b, conf_thr)
                st.subheader("🚨 Status kejadian pintu")
                if res["label"] == "senyap":
                    status = "Senyap"
                    status_card("😴", "Audio senyap", "info", "Tidak ada frame aktif untuk dianalisis.", [])
                    st.session_state.last = dict(emo="😴", title="Audio senyap", sub=str(name))
                else:
                    text, level, notif, siren = STATUS.get(
                        res["label"], (f"Kejadian: {res['label']}", "warning", True, False))
                    if res["uncertain"]:
                        status = f"Tidak pasti ({res['label']})"
                        status_card("🤔", "Belum yakin", "info",
                                    f"Keyakinan {res['conf']:.0%} di bawah ambang {conf_thr:.0%}. "
                                    f"Dugaan terkuat: {res['label']}", [])
                        st.session_state.last = dict(emo="🤔", title=status, sub=str(name))
                    else:
                        status = text
                        emo = EMO.get(res["label"], "🐱")
                        chips = [f"🔔 Notifikasi {'ON' if notif else 'OFF'}",
                                 f"🚨 Sirene {'ON' if siren else 'OFF'}", "🧪 simulasi"]
                        status_card(emo, text, level, f"Kelas: {res['label']} | keyakinan {res['conf']:.0%}", chips)
                        st.session_state.last = dict(
                            emo=emo, title=text, sub=f"{res['label']} | {res['conf']:.0%} | {name}")
                    cc1, cc2 = st.columns(2)
                    cc1.metric("Kelas prediksi", res["label"])
                    cc2.metric("Keyakinan", f"{res['conf']:.1%}")
                    st.bar_chart(pd.Series(res["mean_p"], index=res["classes"], name="probabilitas"), color="#F2709C")
                    st.pyplot(plot_timeline(res))
                    if st.button("💾 Simpan ke histori"):
                        st.session_state.history.append({
                            "waktu": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "file": name,
                            "durasi_s": round(info["dur"], 2), "prediksi": res["label"],
                            "keyakinan": round(res["conf"], 3), "status": status, "model": b["name"]})
                        save_history()
                        st.success("Tersimpan di histori.")

                st.subheader("Analisis sinyal")
                t1, t2, t3, t4, t5 = st.tabs(["Waveform", "Spektrum FFT", "Spektrogram", "MFCC", "Fitur"])
                with t1:
                    st.pyplot(plot_waveform(sig, res["starts"], bc["win_s"], res["keep"]))
                with t2:
                    st.pyplot(plot_spectrum(sig))
                with t3:
                    st.pyplot(plot_spectrogram(sig, bc["n_fft"], bc["hop"]))
                with t4:
                    st.pyplot(plot_mfcc(sig, bc["n_fft"], bc["hop"], bc["n_mfcc"]))
                with t5:
                    if res["keep"].any():
                        segs, _, _, _ = segment_signal(sig, SR, bc["win_s"], bc["hop_s"], bc["gate"])
                        idx = np.where(res["keep"])[0]
                        F = np.array([extract_features(segs[i], SR, bc["n_mfcc"], bc["n_fft"], bc["hop"]) for i in idx])
                        st.dataframe(pd.DataFrame(F, columns=b["names"], index=[f"frame {i}" for i in idx]).T,
                                     use_container_width=True, height=300)
                    else:
                        st.info("Tidak ada frame aktif.")
                plt.close("all")

# ---- 3. Evaluasi -----------------------------------------------------------
with tab_eval:
    b = st.session_state.model
    if b is None:
        st.info("Latih model terlebih dulu.")
    else:
        st.caption(f"{b['name']} | C={b['C']} | fold uji {b['test_fold']} | dilatih {b['trained']} | "
                   f"latih {b['n_train']} frame, uji {b['n_test']} frame")
        a, f = st.columns(2)
        a.metric("Akurasi", f"{b['acc']:.3f}")
        f.metric("F1 macro", f"{b['f1']:.3f}")
        l, r = st.columns(2)
        with l:
            norm = st.toggle("Normalisasi per baris", value=False)
            st.pyplot(plot_cm(b["cm"], b["classes"], norm))
        with r:
            st.write("Precision / recall / F1 per kelas")
            st.dataframe(b["report"].round(3), use_container_width=True)
            st.write("10 fitur dengan F-score ANOVA tertinggi (data latih)")
            top = pd.Series(b["fscores"], index=b["names"]).sort_values(ascending=False).head(10)
            st.bar_chart(top, color="#8E6CEF")
        buf = io.BytesIO()
        joblib.dump(b, buf)
        st.download_button("⬇️ Unduh model (.joblib)", data=buf.getvalue(), file_name="model_suara_pintu.joblib")
        plt.close("all")

# ---- 4. Eksperimen ---------------------------------------------------------
with tab_exp:
    st.write("Bandingkan model dan parameter dengan fold uji yang sama. "
             "Setiap perubahan fitur (MFCC, n_fft) memerlukan ekstraksi ulang sehingga lebih lama.")
    sweeps = st.multiselect("Eksperimen", ["Jenis model", "Parameter C (Logistic Regression)",
                                           "Jumlah koefisien MFCC", "Panjang jendela FFT (n_fft)",
                                           "Seleksi fitur (k)"],
                            ["Jenis model", "Parameter C (Logistic Regression)"])
    if st.button("▶️ Jalankan eksperimen"):
        tf = st.session_state.get("sel_test_fold", 5)
        base_C = st.session_state.get("sel_C", 1.0)
        base_k = int(st.session_state.get("sel_k", 0))
        bar = st.progress(0.0)
        for n, sw in enumerate(sweeps):
            rows = []
            if sw == "Jenis model":
                X, y, fo, _ = get_dataset(cfg)
                for m in MODELS:
                    r = evaluate(X, y, fo, tf, m, base_C, base_k) if len(X) else None
                    if r:
                        rows.append({"Model": m, "Akurasi": r["acc"], "F1 macro": r["f1"]})
            elif sw.startswith("Parameter C"):
                X, y, fo, _ = get_dataset(cfg)
                for cv in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
                    r = evaluate(X, y, fo, tf, "Logistic Regression", cv, base_k) if len(X) else None
                    if r:
                        rows.append({"C": cv, "Akurasi": r["acc"], "F1 macro": r["f1"]})
            elif sw.startswith("Jumlah koefisien"):
                for nm in [8, 13, 20, 30, 40]:
                    X, y, fo, _ = get_dataset({**cfg, "n_mfcc": nm})
                    r = evaluate(X, y, fo, tf, "Logistic Regression", base_C, base_k) if len(X) else None
                    if r:
                        rows.append({"n_mfcc": nm, "Akurasi": r["acc"], "F1 macro": r["f1"]})
            elif sw.startswith("Panjang jendela"):
                for nf in [512, 1024, 2048, 4096]:
                    X, y, fo, _ = get_dataset({**cfg, "n_fft": nf})
                    r = evaluate(X, y, fo, tf, "Logistic Regression", base_C, base_k) if len(X) else None
                    if r:
                        rows.append({"n_fft": nf, "Akurasi": r["acc"], "F1 macro": r["f1"]})
            else:
                X, y, fo, _ = get_dataset(cfg)
                for kk in [10, 20, 40, 0]:
                    r = evaluate(X, y, fo, tf, "Logistic Regression", base_C, kk) if len(X) else None
                    if r:
                        rows.append({"k fitur (0=semua)": kk, "Akurasi": r["acc"], "F1 macro": r["f1"]})
            if rows:
                st.session_state.experiments[sw] = pd.DataFrame(rows)
            bar.progress((n + 1) / len(sweeps))
        if not any(sw in st.session_state.experiments for sw in sweeps):
            st.error("Tidak ada hasil. Pastikan data tersedia dan fold uji valid.")
    for sw, df in st.session_state.experiments.items():
        st.subheader(sw)
        c1, c2 = st.columns([1, 1])
        c1.dataframe(df.round(3), hide_index=True, use_container_width=True)
        c2.bar_chart(df.set_index(df.columns[0])[["Akurasi", "F1 macro"]], color=["#4FB0E5", "#F2709C"])
    if st.session_state.experiments and st.button("Hapus hasil eksperimen"):
        st.session_state.experiments = {}
        st.rerun()

# ---- 5. Histori & Laporan --------------------------------------------------
with tab_hist:
    st.subheader("Histori pengujian")
    if st.session_state.history:
        hdf = pd.DataFrame(st.session_state.history)
        st.dataframe(hdf, hide_index=True, use_container_width=True)
        h1, h2 = st.columns(2)
        h1.download_button("⬇️ Unduh histori (CSV)", hdf.to_csv(index=False), "histori_pengujian.csv", "text/csv")
        if h2.button("Hapus histori"):
            st.session_state.history = []
            HISTORY_FILE.unlink(missing_ok=True)
            st.rerun()
    else:
        st.info("Belum ada histori. Simpan hasil dari tab 'Uji Audio'.")
    st.subheader("Laporan")
    report = build_report(st.session_state.model)
    st.download_button("⬇️ Unduh laporan (Markdown)", report, "laporan_suara_pintu.md", "text/markdown")
    with st.expander("Pratinjau laporan"):
        st.markdown(report)

# Hero diisi paling akhir supaya memuat hasil deteksi terbaru
render_hero(hero_ph)
