# scripts

Outils en ligne de commande. La plupart sont aussi accessibles par un bouton de l'application ou du studio. Ils se lancent **depuis la racine du dépôt**.

| Script | Rôle |
|---|---|
| `export_for_colab.py` | Prépare le zip d'entraînement pour Google Colab |
| `benchmark_models.py` | Évalue tous les modèles sur le benchmark |
| `update_evolution.py` | Régénère l'historique des modèles dans `docs/` |
| `detect_duplicates.py` | Trouve les photos en double ou presque identiques |
| `image_quality.py` | Repère les photos floues, trop sombres, brûlées ou trop petites |
| `mine_hard_negatives.py` | Récolte les photos sans bosse qui trompent le modèle |
| `train_yolo.py` | Entraînement local (l'entraînement habituel se fait sur Colab) |
| `server_sam.py` | Route de détourage SAM, chargée par le serveur |

## Export pour l'entraînement

```bash
python scripts/export_for_colab.py
```

- Toutes les photos du dataset vont dans l'entraînement. La validation est le benchmark.
- Toute photo identique à une photo du benchmark est retirée de l'entraînement, par nom ou par contenu.
- Le zip est écrit dans `dataset/export_colab/`, et copié dans Google Drive (`Mon Drive/YOLO_Dataset/`) si Drive est installé. **Il remplace le zip précédent.**
- `--sources mes_photos,internet` ou `--exclude-sources zenodo` limite les sources.

## Benchmark

```bash
python scripts/benchmark_models.py                      # tous les modèles
python scripts/benchmark_models.py --models NEW.pt      # un seul
python scripts/update_evolution.py                      # mettre à jour l'historique
```

Pour chaque modèle : AP50, précision, rappel et F1 au meilleur seuil, rappel par taille de bosse, et fausses alertes sur les photos saines. Les photos sans fichier d'annotation sont ignorées.

## Doublons et qualité

```bash
python scripts/detect_duplicates.py --raw       # analyse sans rien modifier
python scripts/detect_duplicates.py --backup    # déplace les doublons dans dataset/duplicates_backup/
python scripts/image_quality.py                 # analyse sans rien modifier
python scripts/image_quality.py --quarantine    # met les mauvaises photos de côté
python scripts/image_quality.py --restore-all   # les remet en place
```

L'option `--delete` de ces deux scripts supprime **définitivement** les fichiers. Préférer `--backup` et `--quarantine`.

## Photos pièges

```bash
python scripts/mine_hard_negatives.py --source chemin/vers/voitures_saines --dry-run
```

Le modèle est lancé sur des carrosseries sans bosse : chaque détection est donc une fausse alerte. Ces photos sont ajoutées à l'entraînement comme exemples sans bosse. Le dossier source ne doit contenir **que** des carrosseries saines.
