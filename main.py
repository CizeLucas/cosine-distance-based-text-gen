"""
Project 1 / My First Chatbot
Cizé Lucas and Pâmela Maria

Run with:  python main.py

File layout (sections, in order):
    1. Settings
    2. Text cleaning
    3. File reading / writing
    4. TF-IDF
    5. Corpus (everything computed once for a set of documents)
    6. Part I features
    7. Chatbot (Part II)
    8. Menus & Topics (Part III)
"""

from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from pathlib import Path


# =====================================================================
# 1. Settings
# =====================================================================

SPEECHES_DIR = Path("./speeches")
CLEANED_DIR = Path("./cleaned")
STOP_WORDS_FILE = Path("./stopwords-fr.txt")

CLEANED_PREFIX = "cleaned_"

TOPICS = {
    "1": {
        "name": "Presidential Speeches",
        "raw_dir": SPEECHES_DIR,
        "cleaned_dir": CLEANED_DIR,
        "has_part_one": True,
    },
    "2": {
        "name": "UNESCO SDG 13 - Climate Action",
        "raw_dir": Path("./topics/sdg13_climate"),
        "cleaned_dir": Path("./cleaned_sdg13"),
        "has_part_one": False,
    },
}

PRESIDENT_FIRST_NAMES = {
    "Chirac": "Jacques",
    "Giscard dEstaing": "Valéry",
    "Hollande": "François",
    "Macron": "Emmanuel",
    "Mitterrand": "François",
    "Sarkozy": "Nicolas",
}

# Contractions such as "qu'" or "l'" are expanded before punctuation is removed
CONTRACTIONS = {
    "qu": "que", "j": "je", "d": "de", "n": "ne",
    "s": "se", "c": "ce", "m": "me", "t": "te", "l": "le",  # l' -> le (always masculine)
    "jusqu": "jusque", "lorsqu": "lorsque", "puisqu": "puisque",
}

ABBREVIATIONS = {
    "m": "monsieur", "mm": "messieurs",
    "mme": "madame", "mmes": "mesdames",
    "mlle": "mademoiselle", "dr": "docteur",
}

ABBREVIATION_PATTERN = re.compile(r"\b(?:(mmes|mme|mlle|dr)\.?|(mm|m)\.)(?=\s|$)")
CONTRACTION_PATTERN = re.compile(r"\b(" + "|".join(CONTRACTIONS) + r")['’]")

# Question starters in French for refining chatbot answers
QUESTION_STARTERS = {
    "Peux-tu": "Oui, bien sûr ! ",
    "Pouvez-vous": "Oui, bien sûr ! ",
    "Pourrais-tu": "Oui, bien sûr ! ",
    "Pourriez-vous": "Oui, bien sûr ! ",
    "Est-ce que": "Après analyse des discours, ",
    "Qu'est-ce que": "D'après les discours, ",
    "Qu'est-ce qui": "D'après les discours, ",
    "Pourquoi": "Car, ",
    "Comment": "Après analyse, ",
    "Combien": "Selon les discours, ",
    "Quelles": "D'après les discours, ",
    "Quelle": "D'après les discours, ",
    "Quels": "D'après les discours, ",
    "Quel": "D'après les discours, ",
    "Quand": "D'après les discours, ",
    "Qui": "Selon les textes analysés, ",
    "Que": "D'après les discours, ",
    "Où": "D'après les discours, ",
}

ACCENT_MAP = str.maketrans({
    "à": "a", "â": "a", "ä": "a",
    "é": "e", "è": "e", "ê": "e", "ë": "e",
    "î": "i", "ï": "i",
    "ô": "o", "ö": "o",
    "ù": "u", "û": "u", "ü": "u",
    "ç": "c", "œ": "oe", "æ": "ae",
})

IRREGULAR_VERBS = {
    # être / avoir
    "suis": "etre", "es": "etre", "est": "etre", "sommes": "etre", "etes": "etre", "sont": "etre",
    "etais": "etre", "etait": "etre", "etaient": "etre", "sera": "etre", "seront": "etre", "ete": "etre",
    "ai": "avoir", "as": "avoir", "avons": "avoir", "avez": "avoir", "ont": "avoir",
    "avais": "avoir", "avait": "avoir", "avaient": "avoir", "aura": "avoir", "auront": "avoir",
    # faire / aller / pouvoir / devoir / vouloir / prendre
    "fais": "faire", "fait": "faire", "faisons": "faire", "faites": "faire", "font": "faire", "fera": "faire",
    "vais": "aller", "vas": "aller", "va": "aller", "allons": "aller", "allez": "aller", "vont": "aller",
    "peux": "pouvoir", "peut": "pouvoir", "pouvons": "pouvoir", "pouvez": "pouvoir", "peuvent": "pouvoir",
    "dois": "devoir", "doit": "devoir", "devons": "devoir", "devez": "devoir", "doivent": "devoir",
    "veux": "vouloir", "veut": "vouloir", "voulons": "vouloir", "voulez": "vouloir", "veulent": "vouloir",
    "prends": "prendre", "prend": "prendre", "prenons": "prendre", "prenez": "prendre", "prennent": "prendre",
}

# Ordered from longest suffix to shortest to avoid partial stripping
VERB_SUFFIXES = (
    "erions", "eriez", "erons", "eront", "aient", "asses", "issions", "issiez",
    "erais", "erait", "erent", "ions", "iez", "ons", "ez", "ent", "ais", "ait", "ant",
)


# =====================================================================
# 2. Text cleaning
# =====================================================================

def remove_accents(text: str) -> str:
    """Replace French accented characters with their unaccented equivalents."""
    return text.translate(ACCENT_MAP)


def load_stop_words(path: Path) -> set[str]:
    """Read stop words and normalize them without accents."""
    with open(path, encoding="utf-8") as f:
        return {remove_accents(line.strip().lower()) for line in f if line.strip()}


STOP_WORDS = load_stop_words(STOP_WORDS_FILE)


def clean_text(text: str) -> str:
    """Lowercase, expand abbreviations/contractions, remove accents, punctuation, and digits."""
    text = text.replace("\x9c", "oe").lower()
    text = ABBREVIATION_PATTERN.sub(lambda m: ABBREVIATIONS[m.group(1) or m.group(2)], text)
    text = CONTRACTION_PATTERN.sub(lambda m: CONTRACTIONS[m.group(1)] + " ", text)
    text = remove_accents(text)
    text = re.sub(r"[^\w\s]|_|\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stop_words(words: list[str], stop_words: set[str] = STOP_WORDS) -> list[str]:
    """Return a new list without the stop words."""
    return [w for w in words if w not in stop_words]


def normalize_verb(word: str) -> str:
    """Normalize common conjugated French verbs to their base/infinitive form."""
    if word in IRREGULAR_VERBS:
        return IRREGULAR_VERBS[word]

    # Only strip suffixes on words long enough to keep a meaningful stem
    for suffix in VERB_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)] + "er"

    return word


def tokenize(text: str, stop_words: set[str] = STOP_WORDS) -> list[str]:
    """Clean text, remove stop words, and normalize conjugated verbs."""
    words = remove_stop_words(clean_text(text).split(), stop_words)
    return [normalize_verb(w) for w in words]


# =====================================================================
# 3. File reading / writing
# =====================================================================

def list_of_files(directory: Path, extension: str) -> list[str]:
    """Sorted so the documents are always read in the same order."""
    return sorted(f for f in os.listdir(directory) if f.endswith(extension))


def read_file(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_file(path: Path, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def create_cleaned_files(raw_dir: Path, cleaned_dir: Path) -> None:
    """Write a cleaned copy (lowercase, no punctuation, no accents) of every raw .txt file."""
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    for file_name in list_of_files(raw_dir, ".txt"):
        cleaned = clean_text(read_file(raw_dir / file_name))
        write_file(cleaned_dir / (CLEANED_PREFIX + file_name), cleaned)


def raw_file_name(cleaned_file_name: str) -> str:
    """'cleaned_Nomination_Macron.txt' -> 'Nomination_Macron.txt'"""
    return cleaned_file_name.removeprefix(CLEANED_PREFIX)


def president_name(file_name: str) -> str:
    """'Nomination_Chirac1.txt' or 'cleaned_Nomination_Chirac1.txt' -> 'Chirac'"""
    return re.sub(r"^(?:cleaned_)?Nomination_(.*?)\d*\.txt$", r"\1", file_name)


# =====================================================================
# 4. TF-IDF
# =====================================================================

def tf(text: str) -> dict[str, int]:
    """Count occurrences of each normalized non-stop word in a cleaned text."""
    words = remove_stop_words(text.split())
    return dict(Counter(normalize_verb(w) for w in words))


def idf(document_tfs: list[dict[str, int]]) -> dict[str, float]:
    """IDF(word) = log10(number of documents / number of documents containing the word)"""
    document_count = len(document_tfs)
    document_frequency = Counter()
    for document_tf in document_tfs:
        document_frequency.update(document_tf.keys())  # once per document
    return {word: math.log10(document_count / count) for word, count in document_frequency.items()}


def tf_idf_matrix(vocabulary: list[str], document_tfs: list[dict[str, int]],
                  idf_scores: dict[str, float]) -> list[list[float]]:
    """One row per word (vocabulary order), one column per document."""
    return [[document_tf.get(word, 0) * idf_scores[word] for document_tf in document_tfs]
            for word in vocabulary]


def transpose(matrix: list[list[float]]) -> list[list[float]]:
    if not matrix or not matrix[0]:
        return []
    return [[row[j] for row in matrix] for j in range(len(matrix[0]))]


# =====================================================================
# 5. Corpus
# =====================================================================

def build_corpus(name: str, raw_dir: Path, cleaned_dir: Path) -> dict:
    create_cleaned_files(raw_dir, cleaned_dir)

    file_names = list_of_files(cleaned_dir, ".txt")
    texts = [read_file(cleaned_dir / f) for f in file_names]
    document_tfs = [tf(text) for text in texts]
    idf_scores = idf(document_tfs)
    vocabulary = sorted(idf_scores)

    return {
        "name": name,
        "raw_dir": raw_dir,
        "cleaned_dir": cleaned_dir,
        "file_names": file_names,          # column order of the matrix
        "document_tfs": document_tfs,
        "idf": idf_scores,
        "vocabulary": vocabulary,          # row order of the matrix
        "matrix": tf_idf_matrix(vocabulary, document_tfs, idf_scores),
    }


# =====================================================================
# 6. Part I features
# =====================================================================

def show_presidents(corpus: dict) -> None:
    names = sorted({president_name(f) for f in corpus["file_names"]})
    print("Presidents in the corpus:")
    for name in names:
        print(f"  - {PRESIDENT_FIRST_NAMES.get(name, '?')} {name}")


def show_least_important_words(corpus: dict) -> None:
    """Words whose TF-IDF score is 0 in every document."""
    words = [word for word, row in zip(corpus["vocabulary"], corpus["matrix"]) if sum(row) == 0]
    print(f"{len(words)} words have a TF-IDF score of 0 in every document:\n{words}")


def show_highest_tf_idf_words(corpus: dict, threshold: float = 0.9) -> None:
    """Highest single cells of the matrix (a word inside one particular document)."""
    matrix, vocabulary, file_names = corpus["matrix"], corpus["vocabulary"], corpus["file_names"]
    highest = max(max(row) for row in matrix)

    print(f"Highest TF-IDF score: {highest:.4f}")
    print(f"Words scoring above {threshold:.0%} of it:")
    for word, row in zip(vocabulary, matrix):
        for document_index, score in enumerate(row):
            if score > highest * threshold:
                file_name = file_names[document_index]
                print(f"  '{word}' ({score:.2f}) in {file_name} (President {president_name(file_name)})")


def show_most_used_words_by(corpus: dict, president: str = "Chirac", top: int = 10) -> None:
    """Most frequent words of a president, all of his speeches combined (stop words excluded)."""
    counts = Counter()
    for file_name, document_tf in zip(corpus["file_names"], corpus["document_tfs"]):
        if president_name(file_name) == president:
            counts.update(document_tf)

    print(f"Most used words by President {president}:")
    for word, count in counts.most_common(top):
        print(f"  {word}: {count}")


def show_who_said_nation(corpus: dict, word: str = "nation") -> None:
    counts = Counter()
    for file_name, document_tf in zip(corpus["file_names"], corpus["document_tfs"]):
        if document_tf.get(word, 0) > 0:
            counts[president_name(file_name)] += document_tf[word]

    if not counts:
        print(f"No president mentioned '{word}'.")
        return
    print(f"Presidents who mentioned '{word}': {dict(counts)}")
    print(f"Most often: {counts.most_common(1)[0][0]}")


def presidents_using(corpus: dict, words: list[str]) -> set[str]:
    """Presidents who used at least one of the given words."""
    return {president_name(file_name)
            for file_name, document_tf in zip(corpus["file_names"], corpus["document_tfs"])
            if any(word in document_tf for word in words)}


def show_climate_and_ecology(corpus: dict) -> None:
    climate = presidents_using(corpus, ["climat", "climatique"])
    ecology = presidents_using(corpus, ["ecologie", "ecologique"])
    print(f"Climate: {climate or 'nobody'}")
    print(f"Ecology: {ecology or 'nobody'}")
    print(f"Both:    {(climate & ecology) or 'nobody'}")


# =====================================================================
# 7. Chatbot (Part II)
# =====================================================================

# 1. Tokenising the Question
def tokenise_question(question: str, stop_words: set[str]) -> list[str]:
    """Apply the same preprocessing as the corpus to a user question."""
    return tokenize(question, stop_words)


# 2. Finding Question Words in the Corpus
def find_question_words_in_corpus(
    question: str, word_list: list[str], stop_words: set[str]
) -> list[str]:
    """Return question tokens that exist in the corpus vocabulary."""
    vocabulary = set(word_list)
    question_words = tokenise_question(question, stop_words)
    return [word for word in question_words if word in vocabulary]


# 3. Calculating the Question's TF-IDF Vector
def calculate_question_tfidf(
    question: str,
    word_list: list[str],
    idf_scores: dict[str, float],
    stop_words: set[str],
) -> list[float]:
    """Compute the TF-IDF vector of length M for the user's question."""
    question_words = find_question_words_in_corpus(question, word_list, stop_words)
    question_tf = Counter(question_words)
    return [question_tf.get(word, 0) * idf_scores[word] for word in word_list]


# 4. Calculating Similarity
def dot_product(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute the dot product of two vectors of equal length."""
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same length to compute dot product.")
    return sum(a * b for a, b in zip(vec_a, vec_b))


def vector_norm(vec: list[float]) -> float:
    """Compute the Euclidean norm (magnitude) of a vector."""
    return math.sqrt(sum(a ** 2 for a in vec))


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute the cosine similarity between two vectors (returns 0.0 if either norm is 0)."""
    norm_product = vector_norm(vec_a) * vector_norm(vec_b)
    if norm_product == 0.0:
        return 0.0
    return dot_product(vec_a, vec_b) / norm_product


# 5. Finding the Most Relevant Document
def find_most_relevant_document(
    corpus: dict,
    question_vector: list[float],
    doc_names: list[str],
) -> str | None:
    best_doc = None
    best_score = 0.0
    doc_vectors = transpose(corpus["matrix"])

    for doc, doc_vector in zip(doc_names, doc_vectors):
        score = cosine_similarity(question_vector, doc_vector)
        if score > best_score:
            best_score = score
            best_doc = doc

    return best_doc  # Refers to a file in ./cleaned; map to raw with raw_file_name()


# 6. Generating a Response
def get_highest_tfidf_word_in_question(
    question_vector: list[float],
    vocabulary: list[str],
) -> str | None:
    if not question_vector:
        return None

    max_score = max(question_vector)
    if max_score == 0.0:
        return None

    best_index = question_vector.index(max_score)
    return vocabulary[best_index]


def get_sentence_with_highest_word_tfidf(
    file_name: str,
    target_word: str,
    speeches_dir: Path = SPEECHES_DIR,
) -> str | None:
    if file_name is not None:
        text = read_file(speeches_dir / file_name)
        sentences = text.split(".")

        for sentence in sentences:
            words_sentence = tokenize(sentence)
            if target_word in words_sentence:
                return sentence.strip() + "."
    return None


# 7. Refining a Response
def refine_response(question: str, raw_sentence: str) -> str:
    """Format the extracted sentence with a starter, capital first letter, and final period."""
    sentence = raw_sentence.strip()
    if not sentence:
        return ""

    question_lower = question.strip().lower()
    starter_prefix = ""
    for starter, template in QUESTION_STARTERS.items():
        if question_lower.startswith(starter.lower()):
            starter_prefix = template
            break

    if starter_prefix:
        if starter_prefix.endswith(", "):
            sentence = sentence[0].lower() + sentence[1:]
        else:
            sentence = sentence[0].upper() + sentence[1:]
        response = f"{starter_prefix}{sentence}"
    else:
        response = sentence[0].upper() + sentence[1:]

    response = response[0].upper() + response[1:]
    if response[-1] not in ".!?":
        response += "."

    return response


def answer_question(question: str, corpus: dict) -> str:
    """Run the full Part II pipeline and return the refined answer."""
    question_vector = calculate_question_tfidf(
        question,
        corpus["vocabulary"],
        corpus["idf"],
        STOP_WORDS,
    )

    cleaned_doc = find_most_relevant_document(
        corpus,
        question_vector,
        corpus["file_names"],
    )
    if cleaned_doc is None:
        return "Sorry, I couldn't find any relevant document to answer your question."

    keyword = get_highest_tfidf_word_in_question(question_vector, corpus["vocabulary"])
    if keyword is None:
        return "Sorry, I couldn't identify a relevant keyword in your question."

    original_doc = raw_file_name(cleaned_doc)
    sentence = get_sentence_with_highest_word_tfidf(
        original_doc,
        keyword,
        corpus["raw_dir"],
    )
    if sentence is None:
        return f"The most relevant document is {original_doc}, but no sentence containing '{keyword}' was found."

    return refine_response(question, sentence)


def chatbot_mode(corpus: dict) -> None:
    print(f"\nChatbot mode ({corpus['name']}). Press Enter on an empty line to go back.")
    while True:
        question = input("\nYou: ").strip()
        if not question:
            return
        start = time.perf_counter()
        answer = answer_question(question, corpus)
        elapsed = time.perf_counter() - start
        print(f"Bot ({elapsed:.4f}s): {answer}")


# =====================================================================
# 8. Menus & Topics (Part III)
# =====================================================================

PART_ONE_OPTIONS = [
    ("Display the presidents (with first names)", show_presidents),
    ("Least important words (TF-IDF = 0 everywhere)", show_least_important_words),
    ("Words with the highest TF-IDF score", show_highest_tf_idf_words),
    ("Words most used by President Chirac", show_most_used_words_by),
    ("Who mentioned 'Nation' and who said it most", show_who_said_nation),
    ("Who talked about climate and/or ecology", show_climate_and_ecology),
]


def run_menu(title: str, options: list, corpus: dict, exit_label: str = "Back") -> None:
    """Show the menu until the user chooses 0."""
    while True:
        print(f"\n===== {title} =====")
        for number, (label, _) in enumerate(options, start=1):
            print(f"{number}. {label}")
        print(f"0. {exit_label}")

        choice = input("Your choice: ").strip()
        if choice == "0":
            return
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            print()
            options[int(choice) - 1][1](corpus)
        else:
            print("Invalid choice, please type one of the numbers above.")


def part_one_menu(corpus: dict) -> None:
    run_menu("Part I features", PART_ONE_OPTIONS, corpus)


def select_topic() -> dict | None:
    """Let the user choose a topic and build its corpus."""
    print("\n===== Select a Topic =====")
    for key, info in TOPICS.items():
        print(f"{key}. {info['name']}")
    print("0. Quit")

    while True:
        choice = input("Your choice: ").strip()
        if choice == "0":
            return None
        if choice in TOPICS:
            info = TOPICS[choice]
            if not info["raw_dir"].exists() or not list_of_files(info["raw_dir"], ".txt"):
                print(f"No .txt files found in '{info['raw_dir']}'. Please add files there first.")
                continue
            print(f"\nLoading '{info['name']}'...")
            start = time.perf_counter()
            corpus = build_corpus(info["name"], info["raw_dir"], info["cleaned_dir"])
            corpus["has_part_one"] = info["has_part_one"]
            elapsed = time.perf_counter() - start
            print(
                f"Loaded {len(corpus['file_names'])} documents and "
                f"{len(corpus['vocabulary'])} unique words in {elapsed:.4f}s."
            )
            return corpus
        print("Invalid choice, please try again.")


def main() -> None:
    try:
        while True:
            corpus = select_topic()
            if corpus is None:
                break

            options = []
            if corpus.get("has_part_one"):
                options.append(("Access the Part I features", part_one_menu))
            options.append(("Enter chatbot mode", chatbot_mode))

            run_menu(
                f"My First Chatbot - {corpus['name']}",
                options,
                corpus,
                exit_label="Change topic",
            )
    except (KeyboardInterrupt, EOFError):
        print()
    print("Goodbye! :)")


if __name__ == "__main__":
    main()