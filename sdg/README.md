# SDG dataset: sources and how it was made

This folder contains 17 French text files, one for each of the UN Sustainable Development Goals (*Objectifs de développement durable*, ODD). It is a second corpus for the chatbot, alongside the presidential speeches.

## How it was generated

The texts were **written by an AI assistant (Claude, from Anthropic)** in response to our request. No web page was downloaded, scraped or copied. The assistant wrote each text from what it already knew about the 2030 Agenda. That knowledge is general, so the texts give no citation for each sentence.

Each file contains:
- the goal's number and its official French title and description (*« Éliminer la pauvreté sous toutes ses formes et partout dans le monde »*, etc.)
- a summary of the situation and of the goal's main targets, written in the assistant's own words
- one or two sentences on UNESCO's role for that goal

## Reference sources

The content is based on the framework set out in these public documents:
- United Nations, *Transformer notre monde : le Programme de développement durable à l'horizon 2030* (resolution A/RES/70/1, 2015). Source of the 17 goals and their targets.
- The official French SDG pages of the United Nations (un.org/sustainabledevelopment/fr) and of UNESCO (unesco.org).
- The Paris Agreement on climate change (2015), referred to in ODD 13.

These sources were **not consulted directly** while the files were generated. They are the references the content follows.

## Reliability

- The titles and the targets match the official framework.
- Figures are deliberately rough ("des centaines de millions", "près d'un tiers") rather than exact statistics. Check any figure against official UN data before relying on it.
- A few statements describe the situation at the time of writing (for example the new high-seas treaty). They may change over time.

## Formatting rules (so the chatbot can use the texts)

- UTF-8 plain text, French, one file per goal, named `ODD_XX_Title.txt` with a two-digit number so the files sort correctly.
- One sentence per line, and every sentence ends with a period. The chatbot splits sentences on `.`.
- No target numbers such as `1.1` and no decimal points, because they would break the sentence splitting.
- About 400–460 words per file, so the TF-IDF scores mean something.

We checked the corpus by loading it with `build_corpus()` (17 documents, 1,484 unique words) and asking sample questions. Each question picked the expected goal.
