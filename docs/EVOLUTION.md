# Évolution des modèles

> Page générée par `scripts/update_evolution.py` le 13/12/2026 21h05. **Ne pas modifier à la main** : les notes vont dans [notes_modeles.json](notes_modeles.json), puis on relance le script (ou le bouton « Mettre à jour l'évolution » de l'onglet Benchmark).

**Modèle chargé par défaut : `NEW.pt`** — benchmark 🎯 F1 ⚠️ 0,86, AP50 ⚠️ 0,84, seuil conseillé 0,21.

> ⚠️ Score de `NEW.pt` non fiable : environ 80 % des boîtes du benchmark ont été pré-remplies par l'IA du Studio avec ce modèle, puis validées. Il est donc noté en grande partie sur ses propres réponses. Les autres modèles sont jugés sur ces mêmes boîtes : leur classement reste indicatif.

Meilleur F1 parmi les scores comparables : `7:11:26-20h30.pt` (0,73).

## Comment lire ce tableau

- **🎯 Benchmark = la référence.** Photos choisies à la main ; l'export garantit qu'elles ne servent jamais à l'entraînement. Il ne contient que **22 photos** : un écart de quelques points n'est pas significatif (objectif : 30 à 50 photos variées).
- **⚠️ devant un score 🎯** : ne pas le comparer aux autres. Soit il a été mesuré sur une ancienne version du benchmark (moins de photos), soit il est faussé (voir les explications sous le tableau).
- **Test figé (historique).** Figé le 2026-11-15. Les modèles entraînés avant cette date avaient probablement déjà vu ces photos : leur score est gonflé (⚠️ non comparable). Ce test n'est plus régénéré par l'export actuel.
- **Seuil** : seuil de confiance qui maximise le F1 sur le benchmark (appliqué automatiquement dans l'app).
- **Dataset** : photos / bosses d'entraînement, lues dans l'historique des exports Colab (ou dans les notes pour les anciens modèles).

## Courbe

![Score sur le benchmark dans le temps](evolution_score.svg)

## Tous les modèles (du plus ancien au plus récent)

| Modèle | Entraîné le | Dataset (photos / bosses) | 🎯 F1 | 🎯 AP50 | Test figé AP50 | Test figé F1 | Seuil | Note |
|---|---|---|---:|---:|---:|---:|---:|---|
| `new_train_bon.pt` <sub>(archivé)</sub> | 27/10/2026 22h15 | — | ⚠️ 0,19 | ⚠️ 0,05 | ⚠️ 0,45 | ⚠️ 0,53 | 0,02 |  |
| `vraiment_bon.pt` <sub>(archivé)</sub> | 01/11/2026 17h49 | — | ⚠️ 0,09 | ⚠️ 0,01 | ⚠️ 0,35 | ⚠️ 0,48 | 0,01 |  |
| `new_train_v4_backup.pt` <sub>(archivé)</sub> | 01/11/2026 17h52 | — | ⚠️ 0,10 | ⚠️ 0,02 | ⚠️ 0,29 | ⚠️ 0,42 | 0,01 |  |
| `avant.pt` <sub>(archivé, copie de `vraiment_bon.pt`)</sub> | 01/11/2026 19h12 | — | ⚠️ 0,09 | ⚠️ 0,01 | ⚠️ 0,35 | ⚠️ 0,48 | 0,01 |  |
| `tres_bon.pt` <sub>(archivé)</sub> | 02/11/2026 22h39 | — | ⚠️ 0,09 | ⚠️ 0,01 | ⚠️ 0,40 | ⚠️ 0,49 | 0,01 |  |
| `new_train.pt` <sub>(archivé, copie de `tres_bon.pt`)</sub> | 02/11/2026 22h39 | — | ⚠️ 0,09 | ⚠️ 0,01 | ⚠️ 0,40 | ⚠️ 0,49 | 0,01 |  |
| `26-tres-bon.pt` | 06/11/2026 00h00 | — | 0,56 | 0,49 | ⚠️ 0,83 | ⚠️ 0,82 | 0,12 |  |
| **`NEW.pt`** ⭐ | 06/11/2026 22h06 | — | ⚠️ 0,86 | ⚠️ 0,84 | ⚠️ 0,80 | ⚠️ 0,83 | 0,21 |  |
| `7-11-26__15h00.pt` | 07/11/2026 14h35 | — | 0,67 | 0,68 | ⚠️ 0,79 | ⚠️ 0,83 | 0,20 |  |
| `7:11:26-20h30.pt` | 07/11/2026 20h33 | — | 0,73 | 0,73 | ⚠️ 0,82 | ⚠️ 0,86 | 0,25 |  |
| `7-11-26_23h13.pt` | 07/11/2026 23h15 | — | 0,68 | 0,66 | ⚠️ 0,85 | ⚠️ 0,87 | 0,13 |  |
| `8-11-26_20h04.pt` | 08/11/2026 20h04 | — | 0,71 | 0,67 | ⚠️ 0,81 | ⚠️ 0,86 | 0,10 |  |
| `11-11-26_00h32.pt` | 11/11/2026 00h31 | — | 0,69 | 0,67 | ⚠️ 0,49 | ⚠️ 0,55 | 0,22 |  |
| `best_2026-11-15_17h53.pt` | 15/11/2026 17h59 | — | 0,65 | 0,62 | 0,49 | 0,55 | 0,16 |  |
| `17-11-26_16h00.pt` | 17/11/2026 16h05 | — | 0,69 | 0,65 | 0,61 | 0,67 | 0,13 |  |

⭐ = modèle chargé par défaut par l'app.

Pourquoi certains scores portent un ⚠️ :

- **Test figé** : le modèle a été entraîné avant le gel du test, il avait probablement déjà vu ces photos.
- **🎯 Benchmark, modèles archivés** : mesurés quand il ne contenait que 9 photos.
- **🎯 Benchmark, `NEW.pt`** : environ 80 % des boîtes du benchmark ont été pré-remplies par l'IA du Studio avec ce modèle, puis validées. Il est donc noté en grande partie sur ses propres réponses. Les autres modèles sont jugés sur ces mêmes boîtes : leur classement reste indicatif.
