# 05 – Comparaison avec le modèle en place et publication

Status: resolved
Blocked by: 01, 04

- `python -m training compare` : télécharge le modèle en place (révision lue dans le `Dockerfile`), évalue les deux sur le jeu test du nouveau, dans l'union des Vocabulaires de tags ; écrit un rapport Markdown ; `promote=true` si micro-F1 strictement meilleur et taille ≤ budget.
- `python -m training publish` : envoie `data_science/` sur `martindmv/tagsuggest-models`, donne le sha du commit, met à jour `MODELS_REVISION` dans le `Dockerfile`.

Fait quand : tests de la règle de promotion et de la mise à jour du Dockerfile.

## Comments

2026-12-14 : comparaison réelle, modèle en production `7ee7a9a` contre nouveau modèle, sur 2 339 Questions de fin 2026 : micro-F1 0,186 → 0,421. Publié à la demande de l'utilisateur : révision `9484132` du repo de modèles, Dockerfile mis à jour.
