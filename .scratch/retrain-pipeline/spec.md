# Réentraînement automatique du modèle data science

Status: ready-for-human

(Tickets 01 à 06 faits ; reste le 07, réglages GitHub et Stack Apps.)

## Objectif

Récupérer régulièrement de nouvelles Questions Stack Overflow, réentraîner le modèle data science et le mettre en production s'il fait mieux que le modèle en place, sans intervention humaine sauf la validation finale (merge d'une PR). Vocabulaire : voir `GLOSSARY.md`.

## Constats de départ (2026-12-14)

- Données : `data/stackoverflow_posts.csv`, environ 4 400 Questions, toutes de 2009 (`post_id` autour de 1,98 M). Le modèle ignore donc tout Tag apparu depuis.
- Volume actuel de Stack Overflow, d'après l'API : 787 k Questions en 2023, 398 k en 2024, 109 k en 2025, 20 k en 2026 (≈ 220 par semaine en décembre).
- Le modèle data science (201 Tags) pèse 38 Mo. Les coefficients de la LogReg sont denses, n_tags × n_features : plus de Tags et plus de n-grammes font exploser la taille. Or l'offre gratuite de Render donne 512 Mo de RAM, dont environ 260 Mo déjà utilisés au repos.
- L'entraînement doit utiliser la version de scikit-learn figée dans `requirements-deploy.txt` (pickle).

## Décisions

| Sujet | Décision | Pourquoi |
|---|---|---|
| Source | API Stack Exchange `/2.3/questions` | Automatisable, filtre par date de création. Le Data Explorer est manuel, BigQuery n'est plus mis à jour |
| Délai de stabilisation | On ne récupère que les Questions de plus de 7 jours | Les Tags d'une Question récente sont souvent corrigés dans les premiers jours |
| Stockage | Repo *dataset* Hugging Face `martindmv/tagsuggest-data`, un fichier CSV par collecte sous `questions/` | Hors git, donc pas de redéploiement Render à chaque collecte ni de dépôt qui grossit. Versionné : chaque modèle note la révision des données qui l'a entraîné |
| Format | Format long existant : `post_id, tag_name, tag_position, title`, plus `creation_date` (epoch) pour les nouvelles collectes | Même lecture que le Lab 1 |
| Split | **Temporel** sur `post_id` : 80 % les plus anciennes en train, 10 % suivantes en val, 10 % les plus récentes en test | Mesure la qualité sur des Questions postérieures à l'entraînement, comme en production. Le jeu test est toujours postérieur à l'entraînement du modèle en place : pas de fuite lors de la comparaison |
| Vocabulaire de tags | Tags présents sur ≥ 10 Questions **du train** | Un Tag qui n'existe qu'en val ou en test ne peut pas être appris |
| Comparaison | Modèle en place contre nouveau modèle, sur le même jeu test, dans l'espace union des deux Vocabulaires de tags. Promotion si micro-F1 strictement meilleur **et** taille du modèle ≤ budget | Les deux modèles n'ont pas le même Vocabulaire de tags |
| Mise en production | Upload sur `martindmv/tagsuggest-models` puis PR qui change `MODELS_REVISION` dans le `Dockerfile` | Un humain valide avant le redéploiement Render |
| BERT | Hors du workflow | Pas de GPU gratuit sur GitHub Actions |
| Lab 1 | Inchangé (split aléatoire, CSV versionné) | C'est la trace du PoC |

## Tickets

Voir `issues/`.
