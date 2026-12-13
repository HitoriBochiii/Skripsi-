"""Aplikasi lokal untuk membaca hasil simulasi adaptasi pengguna baru."""
from hashlib import sha256
from pathlib import Path
import json

import pandas as pd
import streamlit as st

from replay import load_tables, participant_metrics, comparison

DATA = Path(__file__).resolve().parent / "app_data"
SCHEMES = {"base": "Tanpa adaptasi", "a": "(a) Normalisasi personal", "b": "(b) Kalibrasi intersep",
           "c": "(c) Fine-tuning", "a+b": "(a)+(b) Normalisasi dan kalibrasi",
           "a+c": "(a)+(c) Normalisasi dan fine-tuning"}
TEAL = "#086d66"
AMBER = "#ae5428"
st.set_page_config(page_title="Simulasi adaptasi pengguna baru", layout="wide")


@st.cache_data(show_spinner=False)
def verified_tables(stamps):
    report = json.loads((DATA / "verification.json").read_text())
    manifest = json.loads((DATA / "manifest.json").read_text())
    if not report["passed"] or sha256((DATA / "manifest.json").read_bytes()).hexdigest() != report["manifest_sha256"]:
        raise ValueError("Gerbang verifikasi belum lulus untuk manifest ini.")
    if any(sha256((DATA / f).read_bytes()).hexdigest() != h for f, h in manifest["exports"].items()):
        raise ValueError("Gerbang verifikasi belum lulus.")
    return load_tables(DATA)


def fmt(value):
    return "—" if pd.isna(value) else f"{value:.3f}".replace(".", ",")


def table(frame):
    st.html('<div class="table-wrap">' + frame.to_html(index=False, border=0, na_rep="—", escape=True)
            + "</div>")


def timeline(windows, frame, k, n, scheme):
    base = windows.merge(frame[["episode_id", "order_rank"]], on="episode_id")
    base["soal"] = base.order_rank + 1
    scored = frame.dropna(subset="prob_new")
    x = {"field": "minute", "type": "quantitative", "title": "Menit sejak awal sesi pertama"}
    y = {"field": "prob", "type": "quantitative", "title": "Probabilitas overload", "scale": {"domain": [0, 1]}}
    layers = []

    def layer(data, mark, enc):
        return {"data": {"values": data}, "mark": mark, "encoding": enc}

    def shade(intervals, color):
        layers.append(layer(intervals, {"type": "rect", "color": color, "opacity": 0.5},
                            {"x": dict(x, field="awal"), "x2": {"field": "akhir"}}))

    if k:
        shade([{"awal": 0, "akhir": k}], "#f7d79f")
    if n:
        shade([{"awal": r.start_minutes, "akhir": r.end_minutes} for r in frame.itertuples() if r.order_rank < n],
              "#c0d6e9")
    layers.append(layer([{"minute": v} for v in frame.start_minutes],
                        {"type": "rule", "color": "#a8b5b9", "strokeDash": [2, 4]}, {"x": x}))
    layers.append(layer(base[["minute", "prob", "soal"]].to_dict("records"),
                        {"type": "line", "color": TEAL, "strokeWidth": 2.3, "point": {"size": 12}},
                        {"x": x, "y": y, "detail": {"field": "soal", "type": "nominal"},
                         "order": {"field": "minute"}, "tooltip": [{"field": f} for f in ["soal", "minute", "prob"]]}))
    layers.append(layer([{"prob": float(base.threshold_youden.iloc[0])}],
                        {"type": "rule", "color": TEAL, "strokeDash": [6, 4]}, {"y": y}))
    for suffix, color, shape in [("base", "#303f50", "diamond"), ("new", AMBER, "circle")]:
        if suffix == "new" and scheme == "base":
            continue
        points = [{"minute": r.end_minutes, "prob": getattr(r, "prob_" + suffix), "soal": r.order_rank + 1}
                  for r in (frame if suffix == "base" else scored).itertuples()]
        layers.append(layer(points, {"type": "point", "shape": shape, "filled": True, "size": 82, "color": color},
                            {"x": x, "y": y, "tooltip": [{"field": f} for f in ["soal", "minute", "prob"]]}))
    st.vega_lite_chart(spec={"height": 195, "layer": layers}, width="stretch", theme=None)


def participant_view(code, track, scheme, point, k, n, ep, pred, windows):
    frame = comparison(ep[ep.code.eq(code)], pred[pred.code.eq(code)], track, scheme, point)
    scored = frame.dropna(subset="prob_new")
    st.subheader(f"{code} · {SCHEMES[scheme]}")
    score = {side: participant_metrics(scored.y, scored["prob_" + side], scored["predicted_" + side])
             for side in ("base", "new")}
    cols = st.columns(4)
    for col, (key, label) in zip(cols, [("auc", "AUC dalam-peserta"), ("correct", "Benar / dinilai"),
                                       ("prob_overload", "Rerata p · overload"), ("prob_nonoverload", "Rerata p · non-overload")]):
        def value(side):
            return f"{score[side][key]} / {len(scored)}" if key == "correct" else fmt(score[side][key])
        with col.container(border=True):
            st.caption(label)
            st.markdown(f"**{value('base')}**" + (f" → **{value('new')}**" if scheme != "base" else ""))
    if scored.empty:
        st.info("Semua soal digunakan untuk adaptasi. Tidak ada episode uji untuk menghitung metrik.")
    elif pd.isna(score["base"]["auc"]):
        st.info("AUC tidak dapat dihitung: peserta tidak memiliki soal overload dan non-overload pada himpunan uji.")
    st.markdown("#### Skor overload sepanjang sesi")
    timeline(windows[windows.code.eq(code)], frame, k, n, scheme)
    desc = "Garis hijau mengikuti skor A-ens di setiap window. Garis hijau putus-putus menunjukkan ambang Youden A-ens. Garis vertikal menandai awal soal."
    desc += " Wajik menunjukkan probabilitas model umum " + track.replace("_", "-") + " pada akhir soal."
    if scheme != "base":
        desc += " Titik jingga menunjukkan hasil adaptasi. Urutan angka pada kartu adalah umum → adaptasi."
    if k:
        desc += " Arsiran kuning menandai menit normalisasi."
    if n:
        desc += " Arsiran biru menandai soal berlabel untuk adaptasi."
    st.caption(desc)
    st.markdown("#### Hasil per soal")
    result = pd.DataFrame({"Soal": frame.order_rank + 1, "Kesulitan": frame.difficulty,
                           "Rating": frame.difficulty_rating, "Label": frame.y.map({1: "Overload", 0: "Non-overload"}),
                           "Status": frame.prob_new.notna().map({True: "Dinilai", False: "Data adaptasi"})})
    for side, title in [("base", "umum"), ("new", "adaptasi")]:
        if side == "new" and scheme == "base":
            continue
        result["p " + title] = frame["prob_" + side].map(fmt)
        result["Ambang " + title] = frame["threshold_" + side].map(fmt)
        result["Prediksi " + title] = frame["predicted_" + side].map({1: "Overload", 0: "Non-overload"}).fillna("—")
    table(result)
    st.caption("Metrik kedua model dihitung pada soal berstatus Dinilai. Sumber prediksi episode dan ambang per fold tercatat di manifest.json.")


def summary_view(summary, track):
    st.subheader("Ringkasan seluruh peserta")
    scheme = st.selectbox("Skema ringkasan", list(SCHEMES)[1:], format_func=SCHEMES.get, key="summary_scheme")
    rows = summary[summary.track.eq(track)]
    new = rows[rows.scheme.str.replace(r"[()]", "", regex=True).eq(scheme) & ~rows.model.str.endswith(" baseline")]
    base = rows[rows.model.str.endswith(" baseline") & rows.point.isin(new.point)]
    s = pd.concat([base.assign(jenis="Umum"), new.assign(jenis="Adaptasi")], ignore_index=True)
    st.markdown("#### AUC gabungan dan selang kepercayaan 95%")
    common = {"y": {"field": "point", "type": "ordinal", "sort": new.point.tolist(), "title": "Titik"},
              "yOffset": {"field": "jenis"}, "color": {"field": "jenis", "type": "nominal", "title": "Model",
              "scale": {"domain": ["Umum", "Adaptasi"], "range": [TEAL, AMBER]}}}
    axis = {"type": "quantitative", "scale": {"domain": [0, 1]}, "title": "AUC"}
    spec = {"height": max(130, len(new) * 35), "encoding": common, "layer": [
        {"mark": {"type": "rule", "strokeWidth": 2}, "encoding": {"x": dict(axis, field="auc_ci_lo"), "x2": {"field": "auc_ci_hi"}}},
        {"mark": {"type": "point", "filled": True, "size": 70}, "encoding": {"x": dict(axis, field="auc")}}]}
    st.vega_lite_chart(s, spec=spec, width="stretch", theme=None)
    st.caption("Titik menunjukkan AUC. Garis mendatar menunjukkan selang bootstrap 95% per peserta. Setiap pasangan memakai episode uji yang sama.")
    s = s.sort_values(["point", "jenis"], ascending=[True, False])
    result = pd.DataFrame({"Titik": s.point, "Model": s.jenis, "Episode uji": s.episodes, "Peserta": s.participants})
    for col, prefix, label in [("auc", "auc", "AUC"), ("balanced_accuracy", "balacc", "BalAcc")]:
        result[label] = s[col].map(fmt)
        result["CI 95% " + label] = s[prefix + "_ci_lo"].map(fmt) + " – " + s[prefix + "_ci_hi"].map(fmt)
    result["AUC dalam-peserta"] = s.within_person_auc.map(fmt)
    table(result)
    st.caption("Sumber: summary_all_schemes.csv, exp04. Berkas resmi menyediakan CI untuk AUC gabungan dan BalAcc.")


try:
    ep, pred, windows, summary = verified_tables(tuple(p.stat().st_mtime_ns for p in sorted(DATA.iterdir())))
except (FileNotFoundError, KeyError, ValueError):
    st.error("Data belum siap. Jalankan prepare_data.py dan verify_data.py dari folder aplikasi.")
    st.stop()

st.html("""<style>
.block-container {padding-top:2.2rem; padding-bottom:2rem; max-width:1450px}
h1,h2,h3 {letter-spacing:-0.025em}
.table-wrap {overflow:auto; max-height:29rem}
.table-wrap table {border-collapse:collapse; width:100%; font-size:.86rem; font-variant-numeric:tabular-nums}
.table-wrap th,.table-wrap td {text-align:left; padding:.48rem .6rem; border-bottom:1px solid #dde7e6; white-space:nowrap}
.table-wrap th {background:#eaf2f1; color:#234541; position:sticky; top:0}
</style>""")
with st.sidebar:
    st.header("Pengaturan simulasi")
    code = st.selectbox("Peserta", sorted(ep.code.unique()))
    track = st.radio("Track model", ["A_ens", "B3"], format_func=lambda t: t.replace("_", "-"), horizontal=True)
    scheme = st.selectbox("Skema peserta", list(SCHEMES), format_func=SCHEMES.get)
    k = st.selectbox("Menit normalisasi (k)", [1, 2, 3, 5]) if scheme in {"a", "a+b", "a+c"} else 0
    n = st.selectbox("Soal awal berlabel (n)", [1, 2, 3]) if scheme in {"b", "c", "a+b", "a+c"} else 0
    point = ",".join(([f"k={k}"] if k else []) + ([f"n={n}"] if n else [])) or "semua"
    st.divider()
    st.caption("Prediksi outer LOPO · 17 peserta · 126 episode")
st.title("Simulasi adaptasi pengguna baru")
person_tab, all_tab = st.tabs(["Per peserta", "Ringkasan semua"])
with person_tab:
    participant_view(code, track, scheme, point, k, n, ep, pred, windows)
with all_tab:
    summary_view(summary, track)

