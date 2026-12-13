# docs

| Fichier | Contenu |
|---|---|
| [EVOLUTION.md](EVOLUTION.md) | Historique de tous les modèles et de leurs scores. Page générée, ne pas la modifier à la main |
| `evolution_score.svg` | Courbe des scores, générée en même temps |
| `notes_modeles.json` | Notes sur chaque modèle, reprises dans l'historique |
| `banniere.svg` | Bannière du README principal |

Pour régénérer l'historique après un benchmark :

```bash
python scripts/update_evolution.py
```

La même commande met à jour la ligne « Modèle chargé par défaut » du README principal.
