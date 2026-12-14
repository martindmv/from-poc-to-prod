# 03 – Collecte via l'API Stack Exchange

Status: resolved
Blocked by: 02

`python -m training fetch` :
- fenêtre : de la date de création la plus récente déjà collectée (ou `--start`, 2026-01-01 par défaut) jusqu'à maintenant − 7 jours ;
- `/2.3/questions?site=stackoverflow&sort=creation&order=asc`, 100 par page, au plus `--max-pages` pages ; s'il en reste, la collecte suivante reprend où celle-ci s'est arrêtée ;
- clé facultative `SE_API_KEY` (300 requêtes/jour sans clé par IP, 10 000 avec) ; respecter `backoff` ;
- Titres décodés (`html.unescape`) ;
- écrit une nouvelle collecte sur le Hub et donne le nombre de Questions ajoutées (sortie `new_questions` pour GitHub Actions).

Fait quand : tests avec l'API simulée (pagination, backoff, unescape, fenêtre) ; rattrapage 2026 fait une fois.

## Comments

2026-12-14 : rattrapage du 2026-01-01 au 2026-12-07 fait sans clé (≈ 210 requêtes) : 20 400 Questions, révision `41a8311`. La pagination déplace `fromdate` plutôt que d'utiliser `page=N`, pour ne jamais demander de pages profondes.
