# notebooks

`google_colab_sheet.ipynb` entraîne le détecteur de bosses sur Google Colab, avec un GPU T4 gratuit.

## Préparation

1. Créer le zip d'entraînement avec le studio ou avec [`scripts/export_for_colab.py`](../scripts/README.md).
2. Ouvrir le notebook dans Colab et choisir **Exécution → Modifier le type d'exécution → GPU T4**.
3. Donner accès au zip, d'une de ces trois façons :
   - le glisser dans le panneau Fichiers de Colab ;
   - monter Google Drive, si le zip est dans `YOLO_Dataset/` ;
   - ajouter l'identifiant du fichier Drive dans les **Secrets** de Colab (icône clé), sous le nom `DATASET_FILE_ID`.
4. **Exécution → Tout exécuter**.

## Contenu

| Cellule | Rôle |
|---|---|
| 1 | Récupère et vérifie le dataset |
| 2 | Installe Ultralytics et vérifie le GPU |
| 2b | Notifications Telegram (facultatif) |
| 3 | Entraîne le modèle |
| 4 | Évalue par type de photo et par taille de bosse, et règle le seuil de confiance |
| 5 | Essai sur ses propres photos |
| 6 | Télécharge le modèle, sa fiche et l'export CoreML |

## Réglages principaux

| Réglage | Valeur |
|---|---|
| Modèle de départ | `yolo26s.pt` |
| Résolution | 1024 px |
| Époques | 120, avec arrêt anticipé après 50 sans progrès |
| Taille de lot | 16 (passer à 8 si la mémoire manque) |
| Optimiseur | AdamW, taux d'apprentissage 0,0005 |

Les variations de couleur et les déformations d'image sont volontairement faibles : une bosse se lit dans les reflets, et des images trop modifiées effacent cette information.

## Secrets

Aucun identifiant n'est écrit dans le notebook. Tout passe par les **Secrets** de Colab.

| Secret | Rôle |
|---|---|
| `DATASET_FILE_ID` | Identifiant Google Drive du zip |
| `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID` | Notifications (facultatif) |
| `TELEGRAM_TOPIC_ID` | Sujet précis d'un groupe Telegram (facultatif) |

Attention : un zip partagé « à toute personne disposant du lien » est accessible à quiconque obtient cet identifiant. Ne pas le publier.
