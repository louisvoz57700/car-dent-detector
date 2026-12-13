<p align="center">
  <img src="docs/banniere.svg" alt="DentContext AI : trouver les bosses d'une carrosserie et mesurer leur taille en millimètres" width="100%">
</p>

# DentContext AI

**Un détecteur de bosses de carrosserie, avec estimation de leur taille grâce à un tag ArUco.**

On photographie (ou on filme) une portière, une aile ou un capot. Le modèle entoure chaque bosse. Si un petit tag imprimé de 30 mm est posé à côté, l'application donne aussi le diamètre de chaque bosse en millimètres.

*English: a car-body dent detector (YOLO26s, FastAPI) that also estimates dent size in millimetres from a printed 30 mm ArUco tag. Includes the annotation studio, the Colab training notebook and the benchmark tools. Documentation is in French.*

[Avancement](#avancement) · [Fonctionnement](#fonctionnement) · [Installation](#installation) · [Mesurer une bosse](#mesurer-une-bosse) · [Entraîner son modèle](#entraîner-son-modèle) · [Organisation du dépôt](#organisation-du-dépôt)

## Ce que fait le projet

| | |
|---|---|
| **Photo** | Détection des bosses sur une ou plusieurs photos, pièce de carrosserie touchée, comparaison de deux modèles sur la même image. |
| **Taille réelle** | Diamètre en mm calculé à partir d'un tag ArUco de 30 mm, avec un indicateur quand la mesure est approximative. |
| **Vidéo** | Suivi de chaque bosse d'une image à l'autre, pour ne pas la compter deux fois, et reconstruction d'un panorama du panneau filmé. |
| **Caméra en direct** | Détection en continu depuis la webcam de l'ordinateur. |
| **Studio** | Annotation des photos avec pré-détection par l'IA et détourage SAM, recherche de doublons, contrôle de qualité, export pour l'entraînement. |
| **Benchmark** | Comparaison de tous les modèles sur les mêmes photos, jamais utilisées pour l'entraînement. |

## Avancement

Projet personnel en cours de développement, commencé à l'automne 2026.

**Fait**

- [x] Détection sur photo, lot de photos, vidéo et caméra en direct
- [x] Mesure en millimètres par tag ArUco, avec correction de la perspective
- [x] Suivi vidéo et panorama avec ré-identification des bosses
- [x] Reconnaissance de la pièce touchée (33 classes : capot, portières, ailes…)
- [x] Studio d'annotation : environ 900 photos préparées, plus 1 500 issues de deux jeux de données publics
- [x] Entraînement sur Google Colab et historique des modèles
- [x] Motifs à projeter sur la tôle pour faire ressortir les bosses

**En cours**

- [ ] Refaire un benchmark fiable : 30 à 50 photos variées, annotées entièrement à la main

**À faire**

- [ ] Comparer les tailles ArUco à de vraies mesures au pied à coulisse
- [ ] Mieux détecter les grandes déformations, moins bien reconnues que les petites bosses
- [ ] Réduire les bosses manquées sans ajouter de fausses alertes sur les reflets

### Résultats

La mesure la plus propre à ce jour vient du modèle `17-11-26_16h00.pt`, évalué sur 83 photos mises de côté avant son entraînement. Ces photos montrent 197 bosses au total, et 20 photos sont sans bosse :

| Précision | Rappel | F1 | AP50 | Fausses alertes sur les photos saines |
|---:|---:|---:|---:|---:|
| 0,87 | 0,55 | 0,67 | 0,61 | 0 |

**En clair** : quand il signale une bosse, il a raison près de 9 fois sur 10, mais il en manque encore presque la moitié. Le seuil de confiance a été réglé sur ces mêmes photos, ce qui avantage légèrement ces chiffres.

<p align="center"><img src="docs/evolution_score.svg" alt="Courbe du score F1 et AP50 des modèles sur le benchmark, du 6 au 17 novembre 2026" width="720"></p>

Cette courbe utilise le benchmark actuel (22 photos, 325 bosses), qui a deux défauts connus : il est petit, et environ 80 % de ses annotations ont été pré-remplies par l'un des modèles testés. Elle montre une tendance, pas un classement. Le détail de chaque modèle est dans [docs/EVOLUTION.md](docs/EVOLUTION.md).

<!-- modele-actuel:debut -->
**Modèle chargé par défaut : `NEW.pt`** (entraîné le 06/11/2026 22h06) — score benchmark faussé, donc non affiché ici, seuil conseillé 0,21 · [pourquoi, et historique des modèles](docs/EVOLUTION.md)
<!-- modele-actuel:fin -->

## Fonctionnement

```mermaid
flowchart LR
    A[Photos et vidéos] --> B[Studio<br/>annotation]
    B --> C[Export<br/>du dataset]
    C --> D[Google Colab<br/>entraînement YOLO26s]
    D --> E[Modèle .pt]
    E --> F[Benchmark<br/>comparaison]
    E --> G[Application<br/>photo, vidéo, direct]
    E -. pré-détection .-> B
    T[Tag ArUco 30 mm] --> G
```

Le modèle est un **YOLO26s** entraîné sur une seule classe, « bosse », en 1024 px. Les bosses sont petites et souvent visibles uniquement par la déformation d'un reflet, d'où la résolution élevée.

## Installation

Prérequis : Python 3.12 ou plus récent. Le projet est développé sur un Mac Apple Silicon (GPU via Metal). Le code prévoit aussi CUDA et le processeur seul, mais ces deux modes n'ont pas été testés.

```bash
git clone <adresse-du-depot>
cd <dossier-du-depot>

python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r backend/requirements.txt
```

**Ajouter un modèle.** Les poids entraînés ne sont pas dans le dépôt. Il faut placer un modèle YOLO de détection de bosses (`.pt`) dans `backend/models/`, par exemple celui obtenu avec [le notebook d'entraînement](notebooks/README.md). Sans modèle, l'application s'ouvre mais ne peut rien détecter.

**Lancer l'application**, depuis la racine du dépôt :

```bash
uvicorn backend.app.main:app --port 8000
```

| Adresse | Contenu |
|---|---|
| <http://localhost:8000> | Application : photos, vidéo, direct, benchmark |
| <http://localhost:8000/studio> | Studio d'annotation |
| <http://localhost:8000/docs> | Documentation interactive de l'API |

> [!WARNING]
> L'application n'a **ni compte ni mot de passe**, et le studio peut modifier ou supprimer des photos. Elle est faite pour tourner sur sa propre machine. Ne pas l'exposer sur Internet.

## Mesurer une bosse

1. Imprimer un tag ArUco du dictionnaire `DICT_4X4_50`, ID 0, 1 ou 2, avec un carré noir de **30 mm** de côté exactement et une marge blanche autour. Vérifier la taille à la règle après impression.
2. Poser le tag **à plat sur la tôle**, à côté des bosses.
3. Prendre la photo : le tag et les bosses doivent être nets et visibles ensemble.

<details>
<summary>Générer un tag prêt à imprimer</summary>

```bash
python -c "
import cv2
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
tag = cv2.aruco.generateImageMarker(d, 0, 600)
cv2.imwrite('tag_0.png', cv2.copyMakeBorder(tag, 120, 120, 120, 120, cv2.BORDER_CONSTANT, value=255))
"
```

Le carré noir occupe 600 des 840 pixels de l'image : pour obtenir 30 mm, imprimer l'image en **42 mm** de large.
</details>

Les quatre coins du tag permettent de corriger la perspective, puis de convertir la boîte autour de la bosse en millimètres. Deux limites à connaître :

- **La distance au tag compte.** Au-delà d'environ 12 cm, la tôle n'est plus assez plane pour que le calcul tienne : la mesure est signalée comme approximative.
- **C'est la taille de la boîte, pas du creux.** Le diamètre affiché est le plus grand côté de la boîte de détection. Il n'a pas encore été comparé à des mesures réelles.

## Entraîner son modèle

1. Ajouter ses photos dans le studio et les annoter.
2. Choisir 30 à 50 photos variées pour le benchmark et les annoter **à la main**, sans la pré-détection.
3. Exporter le dataset depuis le studio.
4. Ouvrir [le notebook](notebooks/README.md) dans Google Colab et tout exécuter.
5. Déposer le `.pt` obtenu dans `backend/models/`, puis lancer le benchmark.

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| [backend/](backend/README.md) | Serveur FastAPI, interfaces web, détection, mesure, suivi vidéo |
| [scripts/](scripts/README.md) | Export, benchmark, doublons, qualité des photos, historique des modèles |
| [notebooks/](notebooks/README.md) | Entraînement sur Google Colab |
| [dataset/](dataset/README.md) | Emplacement et format des photos d'entraînement (non publiées) |
| [jeux_de_test/](jeux_de_test/README.md) | Emplacement et règles du benchmark (photos non publiées) |
| [projection_motifs/](projection_motifs/README.md) | Motifs à projeter sur la tôle |
| [docs/](docs/README.md) | Historique des modèles |
| [samples/](samples/README.md) | Photos de démonstration de l'interface (non publiées) |

## Photos et données

**Aucune photo ni vidéo n'est publiée ici.** Le `.gitignore` bloque tous les formats d'image et de vidéo, ainsi que les annotations, qui contiennent les noms des fichiers. Chaque dossier concerné garde un README qui décrit ce qu'il doit contenir.

Deux jeux de données externes ont aussi été convertis au format du projet. Ils sont décrits et crédités dans [dataset/README.md](dataset/README.md).

## Licence et crédits

Le projet repose sur [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), distribué sous licence **AGPL-3.0**, qui s'applique aussi aux modèles entraînés avec cet outil. Il utilise également [FastAPI](https://fastapi.tiangolo.com/), [OpenCV](https://opencv.org/), [PyTorch](https://pytorch.org/) et [MobileSAM](https://github.com/ChaoningZhang/MobileSAM).
