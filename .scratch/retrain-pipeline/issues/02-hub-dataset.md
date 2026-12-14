# 02 – Questions sur le Hub et split temporel

Status: resolved
Blocked by: 01

- Créer le repo dataset `martindmv/tagsuggest-data` (public, comme le repo de modèles ; carte avec licence CC BY-SA 4.0 et attribution Stack Overflow).
- Y déposer `data/stackoverflow_posts.csv` comme première collecte (`questions/2009-seed.csv`).
- `training/questions.py` : télécharger toutes les collectes à une révision donnée, les regrouper en une ligne par Question (`post_id`, `title`, `tags`, `creation_date`), dédoublonner par `post_id` (la collecte la plus récente gagne) ; ajouter une collecte.
- `training/dataset.py` : split temporel 80/10/10 sur `post_id`, Vocabulaire de tags (≥ 10 Questions du train), Questions sans Tag du Vocabulaire exclues.

Fait quand : tests du regroupement, du dédoublonnage et du split (aucune Question de test plus ancienne qu'une Question de train).

## Comments

2026-12-14 : repo `martindmv/tagsuggest-data` créé (public, CC BY-SA 4.0), `questions/2009-seed.csv` déposé (révision `d1d9dc2`).
