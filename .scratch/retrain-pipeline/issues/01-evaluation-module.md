# 01 – Métriques partagées dans `tagsuggest.evaluation`

Status: resolved

`tune_threshold` et `evaluate` vivent dans `Lab1 - PoC/tagdata.py`, que le pipeline ne peut pas importer. Les déplacer dans `tagsuggest/evaluation.py`, `tagdata` les ré-exporte (notebooks inchangés).

Ajouter `align_probas(probas, from_vocab, to_vocab)` : remet les probabilités d'un modèle dans un autre Vocabulaire de tags (0 pour un Tag inconnu), pour comparer deux modèles dans l'espace union.

Fait quand : les tests passent, y compris des tests de `align_probas`.
