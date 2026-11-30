# Glossary

**Post**
A Stack Overflow question, identified by its post id. A post has one title and one to five tags.

**Title**
The short text a user wrote to summarise their post. It is the only text the models see.

**Tag**
A topic label attached to a post (e.g. `php`, `c#`). A post's tags are ordered by position.
_Avoid_: label (too generic), category

**Primary tag**
The tag with the lowest position on a post (normally position 0). It is the single thing the models predict for a post.
_Avoid_: main tag

**Top tags**
The K primary tags (K = 20) that are primary for the most posts. They are the only tags a model can predict. Posts whose primary tag is not a top tag are left out of the project entirely.
_Avoid_: classes (except when talking about model outputs), other

**Baseline model**
The classical machine learning model the deep learning model is compared against.

**Deep learning model**
The fine-tuned transformer model (BERT family) that predicts the primary tag from the title.
