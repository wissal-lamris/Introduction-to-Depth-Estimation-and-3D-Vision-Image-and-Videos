"""Interface Streamlit pour la démo KITTI Stereo 2015."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from main import DETECTOR_CACHE, KITTI, KITTI_RAW, MODEL, OUT, VIDEOS, predict

DEMO = "000122"
COLUMNS = {
    "object_id": "Région",
    "median_distance_m": "Distance (m)",
    "median_depth_m": "Profondeur Z (m)",
    "valid_depth_fraction": "Couverture (%)",
    "mask_pixels": "Pixels de la région",
}
st.set_page_config(page_title="Vision 3D · KITTI", page_icon="📐", layout="wide")

STYLE = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap");
:root {
    --cockpit-bg: #070c17;
    --cockpit-panel: #0b1424;
    --cockpit-field: #0f1d33;
    --cockpit-line: #1d4a66;
    --cockpit-soft-line: #1b3550;
    --cockpit-cyan: #22d3ee;
    --cockpit-text: #e6eef8;
    --cockpit-muted: #93a7bf;
    --cockpit-red: #ff8a98;
}
.stApp, .stApp p, .stApp label, .stApp li, .stApp span, .stApp button, .stApp input {
    font-family: Inter, sans-serif;
}
.stApp { background: var(--cockpit-bg); color: var(--cockpit-text); }
.stApp h1, .stApp h2, .stApp h3 {
    font-family: "Space Grotesk", sans-serif;
    letter-spacing: -.01em;
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] {
    max-width: 1280px;
    padding-top: clamp(2.6rem, 4vw, 3.6rem);
}
[data-testid="stSidebar"] {
    background: var(--cockpit-panel);
    border-right: 1px solid var(--cockpit-soft-line);
}
.cockpit-status {
    display: flex; align-items: center; gap: 8px;
    color: var(--cockpit-cyan); font-size: 12px; font-weight: 600; letter-spacing: .14em;
    margin-bottom: .4rem;
}
.cockpit-status::before {
    content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--cockpit-cyan);
}
.vision-heading { margin-bottom: 1.2rem; }
.vision-heading small {
    color: var(--cockpit-cyan); font-size: .78rem; font-weight: 600; letter-spacing: .14em;
    text-transform: uppercase;
}
.vision-heading h1 {
    font-family: "Space Grotesk", sans-serif;
    font-size: clamp(2.4rem, 4.5vw, 3.4rem); line-height: 1; letter-spacing: -.03em;
    color: var(--cockpit-text); padding: 0; margin: .35rem 0 .5rem;
}
.vision-heading p { margin: 0; color: var(--cockpit-muted); font-size: .95rem; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--cockpit-muted); }
[data-baseweb="select"] > div, [data-testid="stNumberInput"] input {
    background: var(--cockpit-field);
    border: 1px solid var(--cockpit-line);
    border-radius: 10px;
}
button[data-testid="stBaseButton-primary"] {
    background: var(--cockpit-cyan); color: #04202a; border: 0;
    border-radius: 10px; font-weight: 600; min-height: 46px;
}
button[data-testid="stBaseButton-primary"]:hover { background: #67e8f9; color: #04202a; }
button[data-testid="stBaseButton-primary"] p { color: #04202a; font-weight: 600; }
button[data-testid="stBaseButton-secondary"] {
    background: transparent; border: 1px solid var(--cockpit-cyan);
    color: var(--cockpit-cyan); border-radius: 10px; font-weight: 600;
}
button[data-testid="stBaseButton-secondary"]:hover { background: rgba(34, 211, 238, .1); color: #67e8f9; border-color: #67e8f9; }
button[data-testid="stBaseButton-secondary"] p { color: inherit; font-weight: 600; }
[data-testid="stTabs"] [role="tablist"] { gap: 8px; }
[data-testid="stTabs"] [role="tab"] {
    height: 40px; padding: 0 18px; border-radius: 999px;
    border: 1px solid var(--cockpit-line); background: transparent; color: #c5d4e6;
}
[data-testid="stTabs"] [role="tab"] p { font-weight: 500; font-size: .92rem; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background: var(--cockpit-cyan); border-color: var(--cockpit-cyan); color: #04202a;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: #04202a; font-weight: 600; }
[data-testid="stTabs"] [role="tablist"]::after,
[data-testid="stTabs"] .react-aria-SelectionIndicator { display: none; }
[data-testid="stTabs"] [role="tablist"] { height: auto; padding-bottom: 4px; }
[role="tabpanel"] [data-testid="stTabs"] [role="tablist"] {
    gap: 22px; border-bottom: 1px solid var(--cockpit-soft-line);
}
[role="tabpanel"] [data-testid="stTabs"] [role="tab"],
[role="tabpanel"] [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    height: auto; padding: 0 0 10px; border: 0; border-radius: 0; background: transparent;
}
[role="tabpanel"] [data-testid="stTabs"] [role="tab"] p { color: var(--cockpit-muted); }
[role="tabpanel"] [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    box-shadow: inset 0 -2px 0 var(--cockpit-cyan);
}
[role="tabpanel"] [data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: var(--cockpit-text); }
[data-testid="stMetric"] {
    background: var(--cockpit-panel); border: 1px solid var(--cockpit-line);
    border-radius: 14px; padding: 1rem 1.15rem;
}
[data-testid="stMetricLabel"] p { color: var(--cockpit-muted); font-size: .82rem; }
[data-testid="stMetricValue"] { font-weight: 600; }
.st-key-nearest_card [data-testid="stMetric"] { background: #1f0c14; border-color: #7f1d2d; }
.st-key-nearest_card [data-testid="stMetricLabel"] p { color: #fda4af; }
.st-key-nearest_card [data-testid="stMetricValue"] { color: var(--cockpit-red); }
[data-testid="stImage"] img, [data-testid="stVideo"] video {
    border-radius: 14px; border: 1px solid var(--cockpit-line);
}
[data-testid="stDataFrame"] {
    border: 1px solid var(--cockpit-line); border-radius: 14px; overflow: hidden;
}
[data-testid="stAlertContainer"] { border-radius: 12px; }
[data-testid="stProgress"] [role="progressbar"] > div > div { background: var(--cockpit-cyan); }
</style>
"""

DATASETS = {"training": "Scènes annotées", "testing": "Scènes de test KITTI"}


@st.cache_resource
def configure_cpu():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)


@st.cache_data(max_entries=8, show_spinner=False)
def run_scene(split, scene, model_revision):
    configure_cpu()
    with TemporaryDirectory(prefix="vision3d_") as temporary:
        folder = Path(temporary)
        predict(scene, split, destination=folder)
        return {
            "annotated": (folder / "annotated.png").read_bytes(),
            "mask": (folder / "foreground.png").read_bytes(),
            "depth": np.load(folder / "depth_m.npy"),
            "disparity": np.load(folder / "disparity.npy"),
            "csv": (folder / "objects.csv").read_bytes(),
            "objects": pd.read_csv(folder / "objects.csv"),
        }


def heatmap(values, valid):
    if not valid.any():
        return np.zeros((*values.shape, 3), dtype=np.uint8), 0.0, 0.0
    low, high = map(float, np.percentile(values[valid], [2, 98]))
    scaled = np.zeros(values.shape, dtype=np.uint8)
    scaled[valid] = np.clip((values[valid] - low) * 255 / max(high - low, 1e-6), 0, 255)
    rgb = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~valid] = 0
    return rgb, low, high


def show_map(values, unit, label):
    colored, low, high = heatmap(values, np.isfinite(values) & (values > 0))
    st.image(colored, width="stretch")
    if high <= 0:
        st.caption("Aucun pixel valide.")
        return
    gradient = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
    legend = cv2.cvtColor(cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    scale, note = st.columns([1, 2])
    with scale:
        st.image(legend, width="stretch")
        st.caption(f"{low:.1f} → {high:.1f} {unit}")
    note.caption(f"{label}. L’échelle va du 2e au 98e percentile. Les pixels noirs sont invalides.")


@st.cache_resource(show_spinner=False)
def pedestrian_detector():
    from src.pedestrian_video import PedestrianDetector

    configure_cpu()
    return PedestrianDetector(DETECTOR_CACHE)


LEVELS = {"danger": "🔴 Danger", "attention": "🟠 Se rapproche", "normal": "🟢 Normal",
          "inconnu": "⚪ Distance inconnue"}


def video_section():
    from src.pedestrian_video import (alert_level, analyse_sequence, display_numbers, find_sequences,
                                      load_detections, missing_parts, needs_analysis, render_video,
                                      track_kinds)

    st.subheader("Détection de piétons et de cyclistes sur vidéo stéréo")
    st.caption("RetinaNet (torchvision, pré-entraîné sur COCO) détecte les personnes sur la caméra gauche (une personne sur un vélo ou une moto est "
               "classée cycliste) et StereoSGBM estime leur distance. Cadre vert : obstacle suivi. "
               "Cadre orange : obstacle qui se rapproche à moins de deux fois le seuil. Cadre rouge et "
               "bandeau : obstacle plus proche que le seuil.")
    for problem in missing_parts(KITTI_RAW):
        st.warning(problem)
    sequences = {sequence["name"]: sequence for sequence in find_sequences(KITTI_RAW)}
    if not sequences:
        st.info(f"Aucune séquence trouvée. Dézippez les séquences KITTI raw (synced+rectified) "
                f"et leur fichier de calibration dans {KITTI_RAW}.")
        return

    choice, limit, speed = st.columns([2, 1, 1])
    name = choice.selectbox("Séquence", list(sequences),
                            format_func=lambda key: f"{key} ({len(sequences[key]['frames'])} images)")
    threshold = limit.slider("Seuil d'alerte (m)", 3.0, 30.0, 10.0, 0.5, format="%.1f m",
                             help="Alerte rouge quand une personne est plus proche que cette distance.")
    step = speed.selectbox("Images analysées", (1, 2, 5),
                           format_func=lambda value: "Toutes" if value == 1 else f"1 sur {value}")
    sequence, destination = sequences[name], VIDEOS / name
    done = not needs_analysis(destination, step)
    st.caption("La détection est faite une seule fois par séquence. Changer ensuite le seuil "
               "régénère seulement la vidéo, en quelques secondes.")
    redo = st.checkbox("Refaire la détection", value=False, disabled=not done)
    if not done and (destination / "detections.csv").is_file():
        st.info("Cette séquence a été analysée avec un autre détecteur ou un autre réglage : "
                "cliquez sur « Analyser la séquence » pour refaire la détection avec RetinaNet.")
    if st.button("Générer la vidéo" if done else "Analyser la séquence", type="primary"):
        bar = st.progress(0.0, text="Préparation…")
        try:
            if redo or not done:
                with st.spinner("Chargement de RetinaNet (environ 150 Mo téléchargés la première fois)…"):
                    detector = pedestrian_detector()
                analyse_sequence(sequence, detector, destination, step, progress=lambda current, total:
                                 bar.progress(current / total, text=f"Détection : image {current}/{total}"))
            render_video(sequence, destination, threshold, progress=lambda current, total:
                         bar.progress(current / total, text=f"Vidéo : image {current}/{total}"))
        except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as error:
            st.error(f"Impossible de traiter la séquence {name}.")
            st.caption(str(error))
            return
        finally:
            bar.empty()
        st.rerun()

    summary_path = destination / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        if summary["threshold_m"] != threshold:
            st.info(f"Vidéo actuelle générée avec un seuil de {summary['threshold_m']:g} m. "
                    "Cliquez sur « Générer la vidéo » pour appliquer le nouveau seuil.")
        cards = st.columns(5)
        cards[0].metric("Piétons", summary["pedestrians"], border=True)
        cards[1].metric("Cyclistes", summary.get("cyclists", 0), border=True)
        cards[2].metric("En danger", summary["pedestrians_in_danger"], border=True)
        cards[3].metric("Première alerte", f"{summary['first_alert_s']:.1f} s"
                        if summary["first_alert_s"] is not None else "—", border=True)
        cards[4].metric("Distance minimale", f"{summary['min_distance_m']:.1f} m"
                        if summary["min_distance_m"] is not None else "—", border=True)
        st.caption("Un piéton ou un cycliste n'est compté qu'à partir de 3 images, ce qui écarte les "
                   "fausses détections isolées.")
        st.video((destination / "pedestrians.mp4").read_bytes())

        detections = load_detections(destination)
        rows = pd.DataFrame(detections)
        if not rows.empty:
            rows["Niveau"] = [LEVELS[alert_level(row, summary["threshold_m"])] for row in detections]
            kinds, numbers = track_kinds(detections), display_numbers(detections)
            rows["track_id"] = pd.array([numbers.get(row["track_id"]) for row in detections], dtype="Int64")
            rows["Type"] = ["Cycliste" if kinds[row["track_id"]] == "cycliste" else "Piéton"
                            for row in detections]
            only_alerts = st.toggle("Afficher seulement les alertes", value=False)
            table = rows[rows["Niveau"] == LEVELS["danger"]] if only_alerts else rows
            st.dataframe(
                table[["time_s", "track_id", "Type", "distance_m", "approach_speed_mps", "confidence", "Niveau"]]
                .rename(columns={"time_s": "Temps (s)", "track_id": "N°", "distance_m": "Distance (m)",
                                 "approach_speed_mps": "Rapprochement (m/s)", "confidence": "Confiance"}),
                hide_index=True, width="stretch", height=260)
        first, second = st.columns(2)
        first.download_button("Télécharger la vidéo", (destination / "pedestrians.mp4").read_bytes(),
                              f"pietons_{name}.mp4", "video/mp4", width="stretch")
        second.download_button("Télécharger les détections (CSV)",
                               (destination / "detections.csv").read_bytes(),
                               f"pietons_{name}.csv", "text/csv", width="stretch")

    summaries = [json.loads(path.read_text()) for path in sorted(VIDEOS.glob("*/summary.json"))
                 if path.parent.name in sequences]
    if summaries:
        st.subheader("Comparaison des séquences analysées")
        st.dataframe(pd.DataFrame(summaries).reindex(columns=[
            "sequence", "duration_s", "pedestrians", "cyclists", "pedestrians_in_danger", "alert_frames",
            "first_alert_s", "min_distance_m", "threshold_m"]).rename(columns={
                "sequence": "Séquence", "duration_s": "Durée (s)", "pedestrians": "Piétons",
                "cyclists": "Cyclistes", "pedestrians_in_danger": "En danger", "alert_frames": "Images en alerte",
                "first_alert_s": "Première alerte (s)", "min_distance_m": "Distance min. (m)",
                "threshold_m": "Seuil (m)"}),
            hide_index=True, width="stretch")


def main():
    st.html(STYLE)
    st.html("""
        <header class="vision-heading">
            <small>KITTI Stereo 2015</small>
            <h1>Vision 3D</h1>
            <p>Estimation de profondeur et distances aux objets</p>
        </header>
    """)
    if not MODEL.is_file():
        st.error("Poids introuvables. Depuis le projet, exécutez main.py train avant de lancer l’interface.")
        st.stop()

    with st.sidebar:
        st.html('<div class="cockpit-status">CAPTEUR STÉRÉO ACTIF</div>')
        st.header("Scène à analyser")
        split = st.selectbox("Dossier KITTI", ("training", "testing"), format_func=DATASETS.get)
        folder = KITTI / split
        scenes = sorted(
            path.stem.removesuffix("_10")
            for path in (folder / "image_2").glob("*_10.png")
            if (folder / "image_3" / path.name).is_file()
            and (folder / "calib_cam_to_cam" / f"{path.stem.removesuffix('_10')}.txt").is_file()
        )
        if not scenes:
            st.error(f"Aucune paire calibrée dans {folder}.")
            st.stop()
        scene = st.selectbox("Identifiant", scenes, index=scenes.index(DEMO) if DEMO in scenes else 0)
        launch = st.button("Analyser la scène", type="primary", width="stretch")
        st.caption("Le CNN repère le premier plan. Chaque boîte représente une région du masque prédit.")

    result_tab, metrics_tab, video_tab = st.tabs(["Analyse de scène", "Évaluation du modèle", "Vidéo piétons"])
    with video_tab:
        video_section()
    with result_tab:
        if launch or "selection" not in st.session_state:
            st.session_state.selection = (split, scene)
        active_split, active_scene = st.session_state.selection
        if (split, scene) != (active_split, active_scene):
            st.info("Cliquez sur « Analyser la scène » pour appliquer votre sélection.")
        active_folder = KITTI / active_split
        with st.spinner(f"Analyse de la scène {active_scene} sur CPU…"):
            try:
                result = run_scene(active_split, active_scene, MODEL.stat().st_mtime_ns)
            except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as error:
                st.error(f"Impossible d’analyser la scène {active_scene}.")
                st.caption(str(error))
                return

        st.subheader(f"Scène {active_scene}")
        st.caption(DATASETS[active_split])
        objects = result["objects"]
        distances = objects["median_distance_m"].dropna()
        first, second, third = st.columns(3)
        first.metric("Régions détectées", len(objects), border=True)
        second.metric("Distances estimées", len(distances), border=True)
        with third.container(key="nearest_card"):
            st.metric("Région la plus proche", f"{distances.min():.1f} m" if len(distances) else "—", border=True)
        annotated, stereo, maps = st.tabs(["Image annotée", "Paire stéréo", "Cartes"])
        with annotated:
            st.image(result["annotated"], width="stretch")
            st.caption("Les numéros sur l’image correspondent aux régions du tableau.")
        with stereo:
            left, right = st.columns(2)
            left.image(str(active_folder / "image_2" / f"{active_scene}_10.png"), caption="Caméra gauche")
            right.image(str(active_folder / "image_3" / f"{active_scene}_10.png"), caption="Caméra droite")
        with maps:
            view = st.radio("Carte à afficher", ("Profondeur", "Disparité", "Masque"), horizontal=True)
            if view == "Profondeur":
                show_map(result["depth"], "m", "Profondeur axiale")
            elif view == "Disparité":
                show_map(result["disparity"], "px", "Disparité")
            else:
                st.image(result["mask"], caption="Masque du premier plan", width="stretch")

        heading, action = st.columns([3, 1], vertical_alignment="center")
        heading.subheader("Distances par région")
        if objects.empty:
            st.info("Aucune région détectée.")
        else:
            action.download_button("Télécharger le CSV", result["csv"],
                                   f"distances_{active_split}_{active_scene}.csv", "text/csv", width="stretch")
            table = objects[list(COLUMNS)].sort_values("median_distance_m").copy()
            table["valid_depth_fraction"] = 100 * table["valid_depth_fraction"]
            st.dataframe(
                table.rename(columns=COLUMNS),
                hide_index=True,
                width="stretch",
                column_config={
                    "Distance (m)": st.column_config.NumberColumn(format="%.2f"),
                    "Profondeur Z (m)": st.column_config.NumberColumn(format="%.2f"),
                    "Couverture (%)": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.1f%%",
                    ),
                },
            )
            st.caption("Les distances sont triées de la plus proche à la plus éloignée. Une cellule vide indique une couverture insuffisante.")


    with metrics_tab:
        train_path = OUT / "training_report.json"
        depth_path = OUT / "depth_report.json"
        if train_path.is_file():
            report = json.loads(train_path.read_text())
            scores = report["test_metrics"]
            st.subheader("Segmentation du premier plan")
            st.caption(f"{len(report['test'])} scènes de test interne · Époque retenue : {report['best_epoch']}")
            for column, (name, key) in zip(st.columns(3), (("IoU", "iou"), ("Précision", "precision"), ("Rappel", "recall"))):
                column.metric(name, f"{scores[key]:.1%}", border=True)
        if depth_path.is_file():
            scores = json.loads(depth_path.read_text())
            st.subheader("Profondeur sur les pixels de test")
            st.caption(f"{scores['scenes']} scènes · Comparaison avec la disparité de référence KITTI")
            for column, (name, value) in zip(st.columns(3), (
                ("MAE", f"{scores['mae_m']:.2f} m"),
                ("RMSE", f"{scores['rmse_m']:.2f} m"),
                ("Couverture", f"{scores['coverage']:.1%}"),
            )):
                column.metric(name, value, border=True)
        if not train_path.is_file() and not depth_path.is_file():
            st.info("Aucun rapport d’évaluation disponible.")


main()
