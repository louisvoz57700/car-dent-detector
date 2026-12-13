# backend/models

Les modèles entraînés vont ici. Ils ne sont **pas dans le dépôt** : environ 20 Mo par modèle de bosses.

## Ajouter un modèle

Copier le fichier `.pt` dans ce dossier, puis relancer le serveur. Il apparaît dans la liste des modèles de l'application.

L'application charge par défaut `NEW.pt` s'il existe. Sinon, elle cherche quelques noms connus, puis prend le premier modèle trouvé.

## Fichiers attendus

| Fichier | Obligatoire | Rôle |
|---|---|---|
| `<nom>.pt` | oui, au moins un | Détection des bosses (YOLO26s, une classe, 1024 px) |
| `<nom>.json` | non | Fiche produite par le notebook : seuil conseillé et scores |
| `<nom>.mlpackage` | non | Export CoreML, utilisé pour le direct sur Mac |
| `car_parts_seg.pt` | non | Segmentation des pièces (33 classes). Sans lui, la pièce touchée n'est pas indiquée |
| `sam/mobile_sam.pt` | non | Détourage assisté dans le studio, téléchargé automatiquement s'il manque |

## Résultats du benchmark

`benchmark_results.json` est publié. Il contient les scores de chaque modèle et il est rempli par `scripts/benchmark_models.py` ou par l'onglet Benchmark. Une version lisible est dans [docs/EVOLUTION.md](../../docs/EVOLUTION.md).
