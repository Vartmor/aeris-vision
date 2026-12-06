"""Streamlit interface for inspecting one local, co-registered image pair."""

import argparse
from pathlib import Path

import streamlit as st

from aeris.demo.analysis import CLASS_LABELS, MASK_LABELS, Analysis, analyze_pair, export_result, overlay


def _reset_pair() -> None:
    st.session_state.pop("analysis", None)
    st.session_state["aligned"] = False


def _inspection(result: Analysis) -> None:
    buildings = result.record["buildings"]
    if not buildings:
        st.info("Bu görüntü çiftinde model bina adayı bulamadı.")
        return
    review_only = st.checkbox("Yalnızca incelemeye ayrılanları göster")
    visible = {b["building_id"]: b for b in buildings if b["manual_review"] or not review_only}
    if not visible:
        st.info("Bu çiftte incelemeye ayrılan aday yok.")
        return
    st.dataframe([
        {"Aday": b["building_id"], "Hasar tahmini": CLASS_LABELS[b["damage_class_id"]],
         "Güven (%)": round(100 * b["confidence"], 2), "İnceleme": "Gerekli" if b["manual_review"] else "Ayrılmadı"}
        for b in visible.values()
    ], hide_index=True)
    selected = st.selectbox("Ayrıntısını görmek istediğin aday", list(visible))
    building = visible[selected]
    image, detail = st.columns([1, 2])
    with image:
        st.image(result.post.crop(building["bbox_xyxy"]), caption="Afet sonrası aday kırpımı", width=160)
    with detail:
        label = CLASS_LABELS[building["damage_class_id"]]
        confidence = f'{100 * building["confidence"]:.2f}'.replace(".", ",")
        st.markdown(f"**Aday {selected} · {label} · %{confidence} güven**")
        st.write("Manuel incelemeye ayrıldı." if building["manual_review"] else "Eşik üstünde kaldı.")
        st.table([
            {"Sınıf": label, "Olasılık (%)": round(100 * building["class_probabilities"][key], 2)}
            for label, key in zip(CLASS_LABELS.values(), result.record["class_order"], strict=True)
        ])


def _show_result(result: Analysis, archive: bytes) -> None:
    st.header("Tahminler")
    buildings = result.record["buildings"]
    review = sum(b["manual_review"] for b in buildings)
    threshold = f'{result.record["calibration"]["candidate_threshold"]:.6f}'.replace(".", ",")
    st.write(f"**{len(buildings)} bina adayı**, {review} aday incelemeye ayrıldı. Sabit güven eşiği {threshold}.")
    compare, masks, table = st.tabs(["Görüntü çifti", "Tahmin maskeleri", "Bina tablosu"])
    with compare:
        st.caption(f"İki görüntünün boyutu {result.pre.width} × {result.pre.height} piksel.")
        pre, post = st.columns(2)
        with pre:
            st.image(result.pre, caption="Afet öncesi", width="stretch")
        with post:
            st.image(result.post, caption="Afet sonrası", width="stretch")
    with masks:
        layer = st.radio("Maske", MASK_LABELS, horizontal=True)
        markers = st.checkbox("İncelemeye ayrılan adayların kutularını göster", value=True)
        if layer == MASK_LABELS[0]:
            st.caption("Turkuaz · Hasarsız  Sarı · Hafif hasar  Turuncu · Ağır hasar  Pembe · Yıkılmış")
        st.image(overlay(result, layer, review_markers=markers), width=min(680, result.post.width),
                 caption="Beyaz kutular incelemeye ayrılan adaylar." if markers else "Afet sonrası görüntü ve maske.")
    with table:
        _inspection(result)
    st.download_button("JSON, CSV ve PNG maskelerini indir", data=archive,
                       file_name="aeris-tahminler.zip", mime="application/zip", on_click="ignore")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path, nargs="?", default=Path("configs/inference.yaml"))
    parser.add_argument("freeze", type=Path, nargs="?", default=Path("outputs/g4/calibration/freeze.json"))
    parser.add_argument("device", nargs="?", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    st.set_page_config(page_title="Aeris Vision · Yerel demo", layout="wide")
    st.title("Aeris Vision · Bina hasarı")
    st.warning(
        "AERIS VISION araştırma amaçlı bir görüntü analizi prototipidir. Tahminler yalnızca uydu "
        "görüntülerinde gözlemlenebilen hasar göstergelerine dayanır. Yapısal güvenlik veya sahada "
        "müdahale kararı için kullanılmamalıdır."
    )
    st.header("Görüntü çiftini yükle")
    st.caption("RGB PNG veya JPEG · Görüntü başına en fazla 20 MiB ve 4.194.304 piksel")
    first, second = st.columns(2)
    with first:
        pre = st.file_uploader("Afet öncesi görüntü", type=("png", "jpg", "jpeg"), key="pre", on_change=_reset_pair)
    with second:
        post = st.file_uploader("Afet sonrası görüntü", type=("png", "jpg", "jpeg"), key="post", on_change=_reset_pair)
    aligned = st.checkbox("İki görüntü aynı alanı gösteriyor ve piksel düzeyinde hizalı.", key="aligned",
                          disabled=pre is None or post is None)
    if st.button("Bina hasarını incele", type="primary", disabled=not aligned or pre is None or post is None):
        st.session_state.pop("analysis", None)
        try:
            with st.spinner("Bina adayları ve hasar tahminleri hesaplanıyor…"):
                result = analyze_pair(pre.getvalue(), post.getvalue(), args.config, args.freeze, args.device)
                st.session_state["analysis"] = (result, export_result(result))
        except (OSError, RuntimeError, ValueError) as error:
            st.error(str(error))
    if aligned and "analysis" in st.session_state:
        _show_result(*st.session_state["analysis"])


if __name__ == "__main__":
    main()
