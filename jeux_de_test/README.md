# jeux_de_test

Contient le **benchmark** : des photos choisies à la main pour comparer les modèles, et jamais utilisées pour l'entraînement. Les photos ne sont pas publiées.

```text
jeux_de_test/
└── dataset_benchmark/
    ├── images/val/    photos
    └── labels/val/    annotations, un .txt par photo
```

## Règles

1. **Jamais dans l'entraînement.** L'export écarte automatiquement toute photo identique à une photo du benchmark.
2. **Annoter à la main.** Si un modèle pré-remplit les annotations, il est ensuite noté sur ses propres réponses et son score est gonflé.
3. **Varier les photos** : grêle, bosse isolée, grande déformation, avec et sans lampe, plusieurs couleurs de carrosserie.
4. **Ajouter des carrosseries saines**, avec un `.txt` vide, pour compter les fausses alertes. Une photo sans `.txt` est considérée comme non annotée et ignorée.
5. **Viser 30 à 50 photos.** En dessous, un écart de quelques points entre deux modèles ne veut rien dire.

## État actuel

Le benchmark compte une vingtaine de photos, et environ 80 % des boîtes ont été pré-remplies par le modèle `NEW.pt`. La règle 2 n'est donc pas respectée : ses scores sont à prendre comme une tendance. Le refaire est la prochaine étape du projet.

## Utilisation

Les photos s'ajoutent et s'annotent dans le studio (dossier Benchmark). L'évaluation se lance depuis l'onglet Benchmark de l'application, ou avec :

```bash
python scripts/benchmark_models.py
```
