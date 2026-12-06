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
    8. Menus
"""

import math
import os
import re
from collections import Counter
from pathlib import Path


# =====================================================================
# 1. Settings
# =====================================================================

SPEECHES_DIR = Path("./speeches")
CLEANED_DIR = Path("./cleaned")
SDG_DIR = Path("./sdg")
CLEANED_SDG_DIR = Path("./cleaned_sdg")  # separate folder so the two corpora never mix
STOP_WORDS_FILE = Path("./stopwords-fr.txt")

CLEANED_PREFIX = "cleaned_"

# When True, the chatbot also shows the most relevant document and keyword of each question
CHATBOT_VERBOSE = True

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

# Question starters in French for refining chatbot answers.
# {source} is replaced by the corpus' source (e.g. "les discours", "les ODD").
QUESTION_STARTERS = {
    "Peux-tu": "Oui, bien sûr ! ",
    "Pouvez-vous": "Oui, bien sûr ! ",
    "Pourrais-tu": "Oui, bien sûr ! ",
    "Pourriez-vous": "Oui, bien sûr ! ",
    "Est-ce que": "Après analyse, ",
    "Qu'est-ce que": "D'après {source}, ",
    "Qu'est-ce qui": "D'après {source}, ",
    "Pourquoi": "Car, ",
    "Comment": "Après analyse, ",
    "Combien": "Selon {source}, ",
    "Quelles": "D'après {source}, ",
    "Quelle": "D'après {source}, ",
    "Quels": "D'après {source}, ",
    "Quel": "D'après {source}, ",
    "Quand": "D'après {source}, ",
    "Qui": "Selon les textes analysés, ",
    "Que": "D'après {source}, ",
    "Où": "D'après {source}, ",
}

# Topics the user can choose from: key -> (name, raw folder, cleaned folder, source used in answers)
CORPORA = {
    "1": ("Presidential speeches", SPEECHES_DIR, CLEANED_DIR, "les discours"),
    "2": ("UNESCO Sustainable Development Goals", SDG_DIR, CLEANED_SDG_DIR, "les ODD"),
}



# =====================================================================
# 2. Text cleaning
# =====================================================================

def load_stop_words(path: Path) -> set[str]:
    """Read a file with one stop word per line and return a set.
    Source: https://github.com/stopwords-iso/stopwords-fr"""
    with open(path, encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


STOP_WORDS = load_stop_words(STOP_WORDS_FILE)


def clean_text(text: str) -> str:
    """Lowercase, expand abbreviations/contractions, remove punctuation and numbers."""
    text = text.replace("\x9c", "oe").lower()  # Deals with "œ" in Hollande's file
    text = ABBREVIATION_PATTERN.sub(lambda m: ABBREVIATIONS[m.group(1) or m.group(2)], text)
    text = CONTRACTION_PATTERN.sub(lambda m: CONTRACTIONS[m.group(1)] + " ", text)
    text = re.sub(r"[^\w\s]|_|\d+", " ", text)  # punctuation, underscores and numbers -> space
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stop_words(words: list[str], stop_words: set[str] = STOP_WORDS) -> list[str]:
    """Return a new list without the stop words."""
    return [w for w in words if w not in stop_words]


def tokenize(text: str, stop_words: set[str] = STOP_WORDS) -> list[str]:
    """Clean a raw text (speech or question) and return its meaningful words."""
    return remove_stop_words(clean_text(text).split(), stop_words)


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
    """Write a cleaned copy (lowercase, no punctuation) of every raw .txt file."""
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
    """Count occurrences of each (non stop) word in a cleaned text."""
    return dict(Counter(remove_stop_words(text.split())))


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
    return [[row[j] for row in matrix] for j in range(len(matrix[0]))]


# =====================================================================
# 5. Corpus
# =====================================================================
# Everything the features and the chatbot need about a set of documents is
# computed once and stored in a dict. To support several topics later (bonus),
# build one corpus per topic folder and pass the selected one to the menus.

def build_corpus(name: str, raw_dir: Path, cleaned_dir: Path, source: str = "les discours") -> dict:
    create_cleaned_files(raw_dir, cleaned_dir)

    file_names = list_of_files(cleaned_dir, ".txt")
    texts = [read_file(cleaned_dir / f) for f in file_names]
    document_tfs = [tf(text) for text in texts]
    idf_scores = idf(document_tfs)
    vocabulary = sorted(idf_scores)

    return {
        "name": name,
        "source": source,                  # how answers refer to the documents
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
# Each feature takes the corpus and prints its result.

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
    ecology = presidents_using(corpus, ["écologie", "écologique"])
    print(f"Climate: {climate or 'nobody'}")
    print(f"Ecology: {ecology or 'nobody'}")
    print(f"Both:    {(climate & ecology) or 'nobody'}")


# =====================================================================
#  Part II
# =====================================================================

# 1. Tokenizing the Question
def tokenize_question(question: str, stop_words: set[str]) -> list[str]:
    """Apply the same preprocessing as the corpus to a user question."""
    return tokenize(question, stop_words)

# 2. Finding Question Words in the Corpus
def find_question_words_in_corpus(
    question: str, word_list: list[str], stop_words: set[str]
) -> list[str]:
    """Return question tokens that exist in the corpus vocabulary."""
    vocabulary = set(word_list)
    question_words = tokenize_question(question, stop_words)
    return [word for word in question_words if word in vocabulary]

# 3. Calculating the Question’s TF-IDF Vector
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

# ---- 4. Calculating Similarity --------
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

    return best_doc # The returned name refers to a file in “./cleaned”
# function that identifies the corresponding file in “./speeches” is raw_file_name() in part 1.3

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
        file_name: str, target_word: str, speeches_dir: Path=SPEECHES_DIR
        )-> str|None:
    if file_name != None:
        text = read_file(speeches_dir/file_name)
        sentences = text.split(".")

        for sentece in sentences:
            words_sentece = clean_text(sentece).split()
            if target_word in words_sentece:
                return sentece.strip() + "."
    return None

# 7. Refining a Response
def refine_response(question: str, raw_sentence: str, source: str = "les discours") -> str:
    """Format the extracted sentence with a starter, capital first letter, and final period."""
    sentence = raw_sentence.strip()
    if not sentence:
        return ""

    # Check if the question starts with any known starter (case-insensitive)
    question_lower = question.strip().lower()
    starter_prefix = ""
    for starter, template in QUESTION_STARTERS.items():
        if question_lower.startswith(starter.lower()):
            starter_prefix = template.format(source=source)
            break

    if starter_prefix:
        # Lowercase the start of the extracted sentence when the starter ends with a comma
        if starter_prefix.endswith(", "):
            sentence = sentence[0].lower() + sentence[1:]
        else:
            sentence = sentence[0].upper() + sentence[1:]
        response = f"{starter_prefix}{sentence}"
    else:
        response = sentence[0].upper() + sentence[1:]

    # Guarantee capital first letter and a full stop at the end
    response = response[0].upper() + response[1:]
    if response[-1] not in ".!?":
        response += "."

    return response

# ----------------------------------------------------------
def answer_question(question: str, corpus: dict, verbose: bool = False) -> str:
    """Run the full Part II pipeline and return the refined answer.
    With verbose=True, also print the most relevant document and the keyword of the question."""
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

    original_doc = raw_file_name(cleaned_doc)
    if verbose:
        print(f"  [Most relevant document: {original_doc}]")

    keyword = get_highest_tfidf_word_in_question(question_vector, corpus["vocabulary"])
    if keyword is None:
        return "Sorry, I couldn't identify a relevant keyword in your question."

    if verbose:
        print(f"  [Word with the highest TF-IDF score: {keyword}]")

    sentence = get_sentence_with_highest_word_tfidf(
        original_doc,
        keyword,
        corpus["raw_dir"],
    )
    if sentence is None:
        return f"The most relevant document is {original_doc}, but no sentence containing '{keyword}' was found."

    return refine_response(question, sentence, corpus["source"])

def chatbot_mode(corpus: dict) -> None:
    print(f"\nChatbot mode ({corpus['name']}). Press Enter on an empty line to go back.")
    while True:
        question = input("\nYou: ").strip()
        if not question:
            return
        print(f"Bot: {answer_question(question, corpus, verbose=CHATBOT_VERBOSE)}")


# =====================================================================
# 8. Menus
# =====================================================================
# A menu is a title and a list of (label, function) pairs. Every function
# receives the corpus. Adding an option = adding one line to a list.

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


def main_options_for(corpus: dict) -> list:
    """The Part I features are about presidents, so they are only offered for the speeches."""
    options = [("Enter chatbot mode", chatbot_mode)]
    if corpus["raw_dir"] == SPEECHES_DIR:
        options.insert(0, ("Access the Part I features", part_one_menu))
    return options


def choose_corpus() -> dict | None:
    """Ask which topic to load; return its corpus, or None to quit."""
    while True:
        print("\n===== Choose a topic =====")
        for key, (name, *_) in CORPORA.items():
            print(f"{key}. {name}")
        print("0. Quit")

        choice = input("Your choice: ").strip()
        if choice == "0":
            return None
        if choice in CORPORA:
            name, raw_dir, cleaned_dir, source = CORPORA[choice]
            print("Loading the corpus...")
            return build_corpus(name, raw_dir, cleaned_dir, source)
        print("Invalid choice, please type one of the numbers above.")


def main() -> None:
    try:
        while (corpus := choose_corpus()) is not None:
            print(f"{len(corpus['file_names'])} documents, {len(corpus['vocabulary'])} unique words.")
            run_menu(f"My First Chatbot - {corpus['name']}", main_options_for(corpus),
                     corpus, exit_label="Change topic")
    except (KeyboardInterrupt, EOFError):
        print()
    print("À bientôt :)")


if __name__ == "__main__":
    main()
