# dataset

Photos d'entraînement et annotations. **Rien n'est publié ici** à part ce README : ni les photos, ni les annotations, qui contiennent les noms des fichiers.

## Organisation attendue

```text
dataset/
├── raw_images/        photos ajoutées par le studio
├── raw_labels/        annotations, un .txt par photo, même nom
├── zenodo/            jeu de données externe : images/ et labels/
├── hail_damage/       jeu de données externe : images/ et labels/
├── hard_negatives/    photos sans bosse qui trompent le modèle
├── export_colab/      zip d'entraînement généré
└── metadata_*.json    origine, éclairage et état de vérification des photos
```

Les dossiers utiles sont créés au premier lancement du serveur. Le plus simple est d'ajouter ses photos depuis le studio, sur <http://localhost:8000/studio>.

## Format des annotations

Format YOLO : une ligne par bosse, avec des valeurs entre 0 et 1.

```text
0 centre_x centre_y largeur hauteur
```

La classe est toujours `0` (bosse). Un fichier `.txt` **vide** signifie que la photo a été vérifiée et ne contient aucune bosse. Une photo **sans fichier** n'est pas encore annotée.

## Composition actuelle

| Source | Photos | Utilisée pour l'entraînement |
|---|---:|---|
| Photos du studio : photos personnelles, images de vidéos, images trouvées en ligne | environ 900 | oui |
| Minor Dents Detection Dataset (Zenodo) | 1 249 | non par défaut |
| Hail Damage (Roboflow) | 245 | non par défaut |

Les sources se choisissent dans le studio avant l'export.

## Crédits des jeux externes

- **Minor Dents Detection Dataset for Car Body Panels**, M. D. Z. Baig, 2025, [doi:10.5281/zenodo.16654735](https://doi.org/10.5281/zenodo.16654735). Présenté dans l'article [arXiv:2508.15431](https://arxiv.org/abs/2508.15431).
- **Hail Damage**, Roboflow Universe, [alexaholly/hail-damage-anbzr](https://universe.roboflow.com/alexaholly/hail-damage-anbzr). Les contours d'origine ont été convertis en boîtes.

Ces jeux ne sont pas redistribués ici. Consulter leur page pour les télécharger et connaître leurs conditions d'utilisation.
