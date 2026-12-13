# backend

Le serveur du projet : une API FastAPI qui détecte et mesure les bosses, et qui sert les deux interfaces web (application et studio).

| Élément | Rôle |
|---|---|
| [app/](app/README.md) | Code du serveur et interfaces web |
| [models/](models/README.md) | Modèles entraînés (non publiés) et résultats du benchmark |
| [storage/](storage/README.md) | Fichiers produits par les analyses (non publiés) |
| [requirements.txt](requirements.txt) | Dépendances Python |

## Lancer le serveur

Depuis la **racine du dépôt** (pas depuis `backend/`) :

```bash
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --port 8000
```

Au premier démarrage, le modèle de détourage MobileSAM (environ 40 Mo) se télécharge automatiquement s'il n'est pas déjà dans `backend/models/sam/`.

Pour ouvrir l'application depuis un autre appareil du réseau local, ajouter `--host 0.0.0.0`. Tous les appareils de ce réseau pourront alors modifier les photos du studio, car il n'y a pas d'authentification.
