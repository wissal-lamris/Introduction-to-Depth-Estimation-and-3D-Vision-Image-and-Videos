# Sujet 23 - Estimation de profondeur et vision 3D

Le projet utilise KITTI Stereo 2015. Placez les dossiers `training` et `testing` dans `data/KITTI`, avec les images `image_2` et `image_3`, la calibration `calib_cam_to_cam` et les masques `training/obj_map`.

## Données utilisées

Les données ne sont pas incluses dans le dépôt (plusieurs Go). Elles proviennent des sources suivantes.

### Images : KITTI Stereo 2015

| Contenu | Source | Emplacement |
|---|---|---|
| Images gauche/droite (`image_2`, `image_3`), masques `obj_map`, disparité de référence `disp_occ_0` | [Kaggle : KITTI Stereo Evaluation 2015](https://www.kaggle.com/datasets/sadeghkalami/kitti-stereo-evaluation-2015) | `data/KITTI/training` et `data/KITTI/testing` |
| Calibration des caméras (`calib_cam_to_cam`), absente de la version Kaggle | [Site officiel KITTI Stereo 2015](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo), lien *Download calibration files* (`data_scene_flow_calib.zip`) | `data/KITTI/training/calib_cam_to_cam` et `data/KITTI/testing/calib_cam_to_cam` |

### Vidéos : KITTI raw (séquences stéréo à 10 images/s)

Téléchargées sur le [site officiel KITTI raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php) (compte gratuit requis) : archive *synced+rectified data* pour chaque séquence et archive *calibration* pour chaque date.

| Séquence | Images | Archive vidéo | Archive de calibration |
|---|---|---|---|
| 2011_09_26_drive_0106 | 227 | `2011_09_26_drive_0106_sync.zip` | `2011_09_26_calib.zip` |
| 2011_09_28_drive_0002 | 376 | `2011_09_28_drive_0002_sync.zip` | `2011_09_28_calib.zip` |
| 2011_09_29_drive_0071 | 1 059 (analysée une image sur deux) | `2011_09_29_drive_0071_sync.zip` | `2011_09_29_calib.zip` |

Les archives sont à dézipper dans `data/KITTI_raw`.

## Exécution sur CPU

Depuis la racine du projet, avec PowerShell et l'environnement existant.

```powershell
.\.venv3D\Scripts\python.exe main.py train --epochs 20
.\.venv3D\Scripts\python.exe main.py evaluate-depth
.\.venv3D\Scripts\python.exe main.py predict 0 --split testing
```

Le script utilise NumPy, OpenCV et PyTorch. L'entraînement enregistre les poids dans `models/kitti_foreground.pt`. Le rapport `outputs/detections/training_report.json` contient les identifiants des scènes d'entraînement, de validation et de test, l'historique et les scores. Pour afficher une scène du test interne, prenez son identifiant dans le champ `test` et passez `--split training`, car cette scène provient du dossier annoté du jeu KITTI.

Le notebook [05_recognition.ipynb](notebooks/05_recognition.ipynb) affiche les rapports et exécute une démonstration sur une scène du test interne.

## Chaîne de traitement

1. Les images KITTI sont fournies rectifiées. OpenCV convertit la paire en niveaux de gris pour StereoSGBM. Les notebooks 01 à 04 couvrent l'exploration, le prétraitement, la comparaison StereoBM/StereoSGBM et la profondeur.
2. StereoSGBM calcule les correspondances et la disparité en pixels. Les matrices de projection KITTI permettent de trianguler la profondeur axiale Z depuis la caméra gauche. Dans le cas rectifié à focales et centres principaux identiques et sans décalage axial entre caméras, la formule se réduit à Z = fB/d.
3. Un CNN compact apprend à segmenter le premier plan à partir des images gauches et des masques `obj_map`. Les scènes annotées sont réparties en 120 pour l'entraînement, 40 pour la validation et 40 pour le test interne. Le choix de l'époque repose sur l'IoU de validation. L'IoU, la précision et le rappel du test sont calculés au niveau pixel.
4. En inférence, les composantes connexes du masque prédit donnent les régions d'objets. Le CSV présente la médiane de Z, la médiane de la distance euclidienne jusqu'à la caméra et la proportion de pixels triangulés. Les estimations sont calculées sur les surfaces visibles. Une région avec moins de 30 pixels valides ou moins de 20 % de couverture reçoit une valeur vide.

Chaque inférence produit dans `outputs/detections/<split>_<scene>/` une image annotée, un masque, un CSV d'objets, la disparité et la profondeur numérique. Les pixels sans estimation de profondeur sont représentés par NaN.

Le modèle prédit une seule classe correspondant au premier plan de KITTI Scene Flow, principalement les véhicules en mouvement annotés. La prédiction repose sur l'apparence d'une image. Des véhicules adjacents peuvent se retrouver dans la même composante et un même véhicule peut produire plusieurs régions.

La commande `evaluate-depth` compare Z à la profondeur dérivée de la disparité de référence KITTI sur les 40 scènes du test interne. Elle écrit `outputs/detections/depth_report.json`. La MAE et la RMSE portent sur les pixels pour lesquels les deux profondeurs sont disponibles. La couverture indique la proportion de pixels de référence ainsi comparés.


## Résultats du test interne

Après 20 époques sur CPU, les poids de l'époque 17 ont été retenus sur la validation. Sur les 40 scènes de test, la segmentation du premier plan obtient une IoU de 46,6 %, une précision de 55,6 % et un rappel de 74,2 %. La profondeur axiale atteint une MAE de 1,45 m et une RMSE de 9,70 m, avec 88,0 % de couverture des pixels de référence.

## Interface Streamlit

Depuis la racine du projet, lancez l’interface avec les poids déjà entraînés.

```powershell
.\.venv3D\Scripts\python.exe -m streamlit run app.py
```

La scène 000122 s’affiche au démarrage. Le panneau latéral permet de choisir une autre paire KITTI. L’interface affiche les images stéréo, les cartes, les distances, le CSV téléchargeable et les métriques du test interne.

## Détection de piétons et de cyclistes sur vidéo, avec alertes

Cette extension applique la chaîne stéréo à des séquences vidéo KITTI raw (10 images par seconde). RetinaNet (ResNet-50 FPN v2 de torchvision, pré-entraîné sur COCO, exécuté sur CPU) détecte les personnes, les vélos et les motos sur la caméra gauche. Une personne dont la partie basse recouvre un deux-roues est classée **cycliste**, les autres sont des **piétons**. StereoSGBM et la triangulation existantes donnent la distance de chaque piéton, calculée comme la médiane des distances au centre de son cadre. Un suivi attribue un identifiant à chaque personne et mesure sa vitesse de rapprochement. Il prédit le déplacement du cadre d'une image à l'autre, puis associe les détections par recouvrement (IoU) ou par distance entre les centres, à condition que les couleurs (histogramme teinte/saturation) se ressemblent et que les distances stéréo restent cohérentes. Une personne perdue (occultée par une voiture, détection manquée) garde son identifiant pendant 3 s. Le suivi est recalculé à partir des détections enregistrées, sans relancer RetinaNet ni StereoSGBM. Une personne n'est comptée qu'à partir de 3 images, et une détection isolée ne déclenche pas d'alerte. Les personnes confirmées sont numérotées #1, #2, #3… dans leur ordre d'apparition ; les détections plus courtes sont affichées sans numéro.

Niveaux d'alerte, pour un seuil réglable (10 m par défaut) :

- **danger** (cadre rouge et bandeau « ALERTE : OBSTACLE PROCHE ») : piéton ou cycliste plus proche que le seuil ;
- **attention** (cadre orange) : piéton ou cycliste qui se rapproche de plus de 1 m/s à moins de deux fois le seuil ;
- **normal** (cadre vert) : personne suivie sans risque ; « N/A » si la profondeur n'est pas disponible.

### Données

Téléchargez sur la [page KITTI raw](https://www.cvlibs.net/datasets/kitti/raw_data.php), pour chaque séquence, l'archive **synced+rectified data** et, une fois par date, l'archive **calibration**. Dézippez-les dans `data/KITTI_raw` sans changer leur organisation :

```
data/KITTI_raw/2011_09_28/calib_cam_to_cam.txt
data/KITTI_raw/2011_09_28/2011_09_28_drive_0016_sync/image_02/data/*.png
data/KITTI_raw/2011_09_28/2011_09_28_drive_0016_sync/image_03/data/*.png
```

Toutes les séquences présentes sont détectées automatiquement, même si l'extraction a ajouté un dossier intermédiaire, et la calibration est retrouvée grâce à la date. En ajouter une ne demande aucune modification du code.

### Exécution

```powershell
.\.venv3D\Scripts\python.exe main.py video                                     # liste les séquences
.\.venv3D\Scripts\python.exe main.py video 2011_09_28_drive_0016_sync --threshold 10
.\.venv3D\Scripts\python.exe main.py video --all
```

Options : `--step N` traite une image sur N, `--max-frames N` limite la longueur et `--reanalyse` refait la détection. Les poids de RetinaNet (environ 150 Mo) sont téléchargés automatiquement dans `models/torchvision` au premier lancement. Une séquence analysée avec un autre détecteur est automatiquement réanalysée.

Chaque séquence produit dans `outputs/videos/<séquence>/` la vidéo annotée `pedestrians.mp4` (H.264), `detections.csv` (image, temps, identifiant, type, cadre, confiance, distance, vitesse de rapprochement) et `summary.json` (piétons, cyclistes, personnes en danger, première alerte, distance minimale). La détection est faite une seule fois. Changer le seuil régénère uniquement la vidéo.

Dans l'interface Streamlit, l'onglet **Vidéo piétons** permet de choisir la séquence et le seuil, de lire la vidéo, de filtrer les alertes et de comparer toutes les séquences analysées.

### Limites

- Avec 128 niveaux de disparité, StereoSGBM ne mesure pas les distances inférieures à environ 3 m. Les bords gauches de l'image n'ont pas non plus de profondeur.
- La vitesse de rapprochement est relative au véhicule : quand la voiture avance, un piéton immobile devant elle « se rapproche ».
- Le traitement n'est pas en temps réel sur CPU (environ 1 image par seconde selon le processeur, détection RetinaNet et stéréo comprises).
