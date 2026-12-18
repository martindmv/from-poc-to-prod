# Glossary

**Question**: A question asked on Stack Overflow, identified by its `post_id`. It is the unit the system reasons about.
_Avoid_: post (Stack Overflow also uses "post" for answers; in this project it only names the source file and its `post_id` column)

**Title**: The one-line text a user wrote to summarise their Question. It is the only input the models see.

**Tag**: A Stack Overflow label (e.g. `python`, `c#`, `.net`) attached to a Question. A Question has between 1 and 5 Tags.

**Suggested Tags**: The set of Tags a model proposes for a Question, given only its Title. A Question can receive several Suggested Tags (multi-label), not just one.

**Threshold**: The minimum probability a Tag needs to be among the Suggested Tags. A Question still gets at least 1 and at most 5 Suggested Tags whatever the Threshold. Each model has a default Threshold, tuned on val, and a request can set another one. Called "Seuil" in the French docs.
_Avoid_: cut-off

**Tag Vocabulary**: The closed set of Tags a model is allowed to suggest: Tags that appear on at least 10 Questions. Rarer Tags are never suggested.
_Avoid_: label space, classes

**Primary Tag**: The Tag in position 0 for a Question. It is not the prediction target: models suggest every Tag, not only the Primary Tag.
