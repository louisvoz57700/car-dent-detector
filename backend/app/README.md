# backend/app

Code du serveur. Le point d'entrée est `main.py`.

## Modules

| Fichier | Rôle |
|---|---|
| `main.py` | Application FastAPI : pages web et analyse de photos |
| `detector.py` | Chargement des modèles YOLO26s, détection, lecture des tags ArUco, images annotées |
| `measure.py` | Conversion d'une boîte en millimètres à partir du tag le plus proche |
| `car_parts.py` | Segmentation des pièces de carrosserie et attribution de chaque bosse à une pièce |
| `video_tracker.py` | Conversion en 30 images/s, suivi des bosses, vidéo annotée |
| `video_scene.py` | Fusion des bosses revues plusieurs fois, vote sur la pièce touchée |
| `panorama.py` | Reconstruction du panneau filmé en une seule image |
| `video_routes.py` | Routes vidéo et caméra en direct |
| `studio.py` | Routes du studio : photos, annotations, doublons, qualité, export, import de vidéos |
| `benchmark_routes.py` | Lancement et lecture du benchmark |
| `model_registry.py` | Seuil conseillé et scores de chaque modèle |
| `schemas.py` | Format des réponses de l'API |
| `dent_tracker_botsort.yaml` | Réglages du suivi vidéo (BoT-SORT, compense les mouvements de la caméra) |
| `dent_tracker.yaml` | Anciens réglages ByteTrack, conservés pour comparaison |
| `templates/index.html` | Application : photos, vidéo, direct, benchmark |
| `templates/studio.html` | Studio d'annotation |

## Routes principales

La liste complète est sur <http://localhost:8000/docs> quand le serveur tourne.

| Méthode | Route | Rôle |
|---|---|---|
| `POST` | `/api/v1/analyze` | Analyser une photo |
| `POST` | `/api/v1/analyze-batch` | Analyser plusieurs photos |
| `GET` | `/api/v1/analyses/{analysis_id}/annotated.jpg` | Image annotée d'une analyse |
| `GET` | `/api/v1/models` | Modèles disponibles et leurs scores |
| `POST` | `/api/v1/video/upload` | Envoyer une vidéo |
| `GET` | `/api/v1/video/stream/{session_id}` | Suivre l'analyse de la vidéo en direct |
| `POST` | `/api/v1/benchmark/start` | Lancer le benchmark |
| `GET` | `/health` | État du serveur et du modèle |

Exemple :

```bash
curl -F "image=@ma_photo.jpg" http://localhost:8000/api/v1/analyze
```

Chaque bosse renvoyée contient sa position, sa confiance et, si un tag ArUco est visible, `real_size_mm`. Le champ `measure_reliable` vaut `false` quand la bosse est trop loin du tag pour une mesure précise.

> [!CAUTION]
> Certaines routes `GET` du studio ont un effet réel : `/api/v1/studio/export-colab` et `/api/v1/studio/export-colab/progress` lancent un export complet et remplacent le zip précédent, y compris sur Google Drive s'il est synchronisé. Ne pas les appeler pour tester.

## Comment la taille est calculée

1. Les quatre coins du tag, dont la taille réelle est connue (30 mm), donnent la transformation entre l'image et le plan de la tôle.
2. Les coins de la boîte de la bosse sont projetés dans ce plan, ce qui corrige la perspective.
3. Le diamètre est le plus grand côté obtenu.
4. La mesure est dite fiable si la bosse est à moins de 4 côtés de tag, soit environ 12 cm. En simulation, l'erreur reste sous 7 % à cette distance, et monte entre 10 et 30 % au-delà.
