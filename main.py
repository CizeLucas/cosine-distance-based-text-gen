"""
Project 1 / My First Chatbot
Authors: Cize Lucas and Pamela Maria

This program analyzes inaugural speeches of French presidents using the TF-IDF
method (Part I) and provides a frequency-based chatbot that answers questions
using cosine similarity (Part II).
"""

import math
import os
import re
from collections import Counter
from operator import itemgetter
from pathlib import Path


# =============================================================================
# Configuration & Constants
# =============================================================================

INPUT_DIR = Path("./speeches")
OUTPUT_DIR = Path("./cleaned")
STOP_WORDS_PATH = Path("./stopwords-fr.txt")

# Mapping of presidents' last names to their first names (Part I - Basic Function 2)
PRESIDENT_FIRST_NAMES: dict[str, str] = {
    "Chirac": "Jacques",
    "Giscard dEstaing": "Valery",
    "Giscard d'Estaing": "Valery",
    "Hollande": "Francois",
    "Macron": "Emmanuel",
    "Mitterrand": "Francois",
    "Sarkozy": "Nicolas",
}

# French contractions and abbreviations for enhanced text cleaning (Bonus Part)
CONTRACTIONS: dict[str, str] = {
    "qu": "que",
    "j": "je",
    "d": "de",
    "n": "ne",
    "s": "se",
    "c": "ce",
    "m": "me",
    "t": "te",
    "l": "le",  # l' -> le (normalized to masculine form)
    "jusqu": "jusque",
    "lorsqu": "lorsque",
    "puisqu": "puisque",
}

ABBREVIATIONS: dict[str, str] = {
    "m": "monsieur",
    "mm": "messieurs",
    "mme": "madame",
    "mmes": "mesdames",
    "mlle": "mademoiselle",
    "dr": "docteur",
}

ABBREVIATED_PATTERN = re.compile(r"\b(?:(mmes|mme|mlle|dr)\.?|(mm|m)\.)(?=\s|$)")
CONTRACTION_PATTERN = re.compile(r"\b(" + "|".join(CONTRACTIONS) + r")['’]")

# Built-in fallback French stop words used only if stopwords-fr.txt is not found
DEFAULT_FRENCH_STOP_WORDS: set[str] = {
    "a", "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle",
    "elles", "en", "et", "eux", "il", "ils", "je", "la", "le", "les", "leur",
    "leurs", "lui", "ma", "mais", "me", "meme", "même", "mes", "moi", "mon",
    "ne", "nos", "notre", "nous", "on", "ou", "où", "par", "pas", "pour",
    "qu", "que", "qui", "sa", "se", "ses", "son", "sur", "ta", "te", "tes",
    "toi", "ton", "tu", "un", "une", "vos", "votre", "vous", "c", "d", "j",
    "l", "à", "m", "n", "s", "t", "y", "été", "étée", "étées", "étés", "étant",
    "suis", "es", "est", "sommes", "êtes", "sont", "serai", "seras", "sera",
    "serons", "serez", "seront", "serais", "serait", "serions", "seriez",
    "seraient", "étais", "était", "étions", "étiez", "étaient", "fus", "fut",
    "fûmes", "fûtes", "furent", "sois", "soit", "soyons", "soyez", "soient",
    "ai", "as", "avons", "avez", "ont", "aurai", "auras", "aura", "aurons",
    "aurez", "auront", "avais", "avait", "avions", "aviez", "avaient", "eu",
    "eue", "eues", "eus", "ayant", "plus", "tout", "tous", "toute", "toutes",
    "aussi", "comme", "donc", "ni", "car", "si", "cet", "cette", "ceux",
    "celle", "celles", "celui", "dont", "entre", "sans", "sous", "vers",
}

# Question starter templates for refining chatbot answers (Part II - Step 7)
QUESTION_STARTERS: dict[str, str] = {
    "Comment": "Après analyse, ",
    "Pourquoi": "Car, ",
    "Peux-tu": "Oui, bien sûr ! ",
    "Pouvez-vous": "Oui, bien sûr ! ",
    "Quel": "D'après les discours, ",
    "Quelle": "D'après les discours, ",
    "Quels": "D'après les discours, ",
    "Quelles": "D'après les discours, ",
    "Qui": "Selon les textes analysés, ",
    "Qu'est-ce": "D'après les discours, ",
    "How": "After analysing the text, ",
    "Why": "Because ",
    "Can you": "Yes, of course! ",
}


# =============================================================================
# Part I - Basic Functions & File Handling
# =============================================================================

def list_of_files(directory: Path | str, extension: str) -> list[str]:
    """Return a sorted list of filenames in `directory` ending with `extension`."""
    files_names = []
    for filename in os.listdir(directory):
        if filename.endswith(extension):
            files_names.append(filename)
    return sorted(files_names)  # Guarantees reading files in a deterministic order


def get_president_name_from_raw_filename(filename: str) -> str:
    """Extract the president's last name from an original speech filename."""
    regex = re.compile(r"Nomination_(.*?)\d*\.txt$")
    return re.sub(regex, r"\1", filename)


def get_president_name_from_cleaned_filename(filename: str) -> str:
    """Extract the president's last name from a cleaned speech filename."""
    regex = re.compile(r"cleaned_Nomination_(.*?)\d*\.txt$")
    return re.sub(regex, r"\1", filename)


def get_original_filename_from_cleaned(cleaned_filename: str) -> str:
    """Map a filename from ./cleaned back to its corresponding filename in ./speeches."""
    if cleaned_filename.startswith("cleaned_"):
        return cleaned_filename[len("cleaned_"):]
    return cleaned_filename


def get_president_full_name(last_name: str) -> str:
    """Associate a first name with a president's last name."""
    first_name = PRESIDENT_FIRST_NAMES.get(last_name, "")
    return f"{first_name} {last_name}".strip() if first_name else last_name


def get_unique_presidents(directory: Path | str = INPUT_DIR) -> list[str]:
    """Return a sorted list of unique presidents' full names from raw speech files."""
    raw_files = list_of_files(directory, ".txt")
    last_names = sorted({get_president_name_from_raw_filename(f) for f in raw_files})
    return [get_president_full_name(name) for name in last_names]


def load_stop_words(path: Path | str = STOP_WORDS_PATH) -> set[str]:
    """Read a stop-words file (one word per line) and return a set of lowercase words.

    Falls back to a built-in French stop-words set if the file is not found.
    """
    stop_words_file = Path(path)
    if not stop_words_file.exists():
        return set(DEFAULT_FRENCH_STOP_WORDS)

    with open(stop_words_file, "r", encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


def remove_stop_words(words: list[str], stop_words: set[str]) -> list[str]:
    """Return a new list of words excluding all stop words."""
    return [w for w in words if w and w.lower() not in stop_words]


def clean_text(text: str) -> str:
    """Lowercase text, expand French abbreviations/contractions, and remove punctuation."""
    text = text.replace("\x9c", "oe").lower()  # Handles ligature encoding in Hollande's speech
    text = ABBREVIATED_PATTERN.sub(
        lambda m: ABBREVIATIONS[m.group(1) or m.group(2)], text
    )
    text = CONTRACTION_PATTERN.sub(
        lambda m: CONTRACTIONS[m.group(1)] + " ", text
    )
    # Replace punctuation, hyphens, underscores, and digits with spaces
    text = re.sub(r"[^\w\s]|_|\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_speeches(text: str) -> list[str]:
    """Clean text and split it into a list of word tokens."""
    cleaned_text = clean_text(text)
    return cleaned_text.split() if cleaned_text else []


def tokenize(text: str, stop_words: set[str]) -> list[str]:
    """Clean text, split into tokens, and remove stop words."""
    tokens = tokenize_speeches(text)
    return remove_stop_words(tokens, stop_words)


def read_original_speech(filename: str, directory: Path | str = INPUT_DIR) -> str:
    """Read and return the raw text of an original speech file."""
    in_path = Path(directory) / filename
    with open(in_path, "r", encoding="utf-8") as f:
        return f.read()


def write_cleaned_speech(
    filename: str, text_content: str, directory: Path | str = OUTPUT_DIR
) -> None:
    """Write cleaned speech text to a file in the cleaned directory."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text_content)


def preprocess_corpus(
    input_dir: Path | str = INPUT_DIR, output_dir: Path | str = OUTPUT_DIR
) -> list[str]:
    """Clean all speech files in `input_dir` and save them to `output_dir`."""
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_files = list_of_files(in_dir, ".txt")
    cleaned_files = []
    for filename in raw_files:
        raw_text = read_original_speech(filename, in_dir)
        tokens = tokenize_speeches(raw_text)
        cleaned_name = f"cleaned_{filename}"
        write_cleaned_speech(cleaned_name, " ".join(tokens), out_dir)
        cleaned_files.append(cleaned_name)

    return cleaned_files


def read_cleaned_speeches(directory: Path | str = OUTPUT_DIR) -> list[tuple[str, str]]:
    """Read all cleaned .txt files in `directory` in sorted order."""
    dir_path = Path(directory)
    filenames = list_of_files(dir_path, ".txt")
    speeches = []
    for filename in filenames:
        with open(dir_path / filename, "r", encoding="utf-8") as f:
            speeches.append((filename, f.read()))
    return speeches


# =============================================================================
# Part I - The TF-IDF Method
# =============================================================================

def tf(text: str, stop_words: set[str]) -> dict[str, int]:
    """Count occurrences of each non-stop word in a cleaned string."""
    cleaned_words = remove_stop_words(text.split(), stop_words)
    return dict(Counter(cleaned_words))


def tf_for_each_document(
    directory: Path | str = OUTPUT_DIR, stop_words: set[str] | None = None
) -> list[tuple[str, dict[str, int]]]:
    """Compute term frequency dictionaries for every document in `directory`."""
    sw = stop_words if stop_words is not None else load_stop_words()
    return [(name, tf(text, sw)) for name, text in read_cleaned_speeches(directory)]


def calculate_tf_for_all_documents(
    directory: Path | str = OUTPUT_DIR, stop_words: set[str] | None = None
) -> Counter:
    """Count total occurrences of every non-stop word across all documents."""
    sw = stop_words if stop_words is not None else load_stop_words()
    word_counter = Counter()
    for _, text in read_cleaned_speeches(directory):
        cleaned_words = remove_stop_words(text.split(), sw)
        word_counter.update(cleaned_words)
    return word_counter


def calculate_idf_of_words(
    directory: Path | str = OUTPUT_DIR, stop_words: set[str] | None = None
) -> dict[str, float]:
    """Compute IDF score for every unique non-stop word in the corpus.

    Formula: IDF(word) = log10(total_documents / documents_containing_word)
    """
    sw = stop_words if stop_words is not None else load_stop_words()
    speeches = read_cleaned_speeches(directory)
    document_count = len(speeches)
    if document_count == 0:
        return {}

    document_frequency: dict[str, int] = {}
    for _, text in speeches:
        unique_words = set(remove_stop_words(text.split(), sw))
        for word in unique_words:
            document_frequency[word] = document_frequency.get(word, 0) + 1

    return {
        word: math.log10(document_count / count)
        for word, count in document_frequency.items()
    }


def calculate_tfidf(
    directory: Path | str = OUTPUT_DIR, stop_words: set[str] | None = None
) -> tuple[list[str], list[list[float]], dict[str, float], list[str]]:
    """Build the corpus TF-IDF matrix (M rows x N columns).

    Returns:
        word_list: Sorted list of M unique words (rows).
        matrix: M x N TF-IDF matrix where matrix[i][j] is the TF-IDF of word i in doc j.
        idf: Dictionary mapping each word to its IDF score.
        doc_names: Sorted list of N cleaned document filenames (columns).
    """
    sw = stop_words if stop_words is not None else load_stop_words()
    speeches = read_cleaned_speeches(directory)
    doc_names = [name for name, _ in speeches]
    idf = calculate_idf_of_words(directory, sw)
    term_frequencies = [tf(text, sw) for _, text in speeches]

    word_list = sorted(idf.keys())
    matrix = [
        [doc_tf.get(word, 0) * idf[word] for doc_tf in term_frequencies]
        for word in word_list
    ]
    return word_list, matrix, idf, doc_names


def transpose(matrix: list[list[float]]) -> list[list[float]]:
    """Transpose a 2D matrix without using any predefined transposition helper."""
    if not matrix or not matrix[0]:
        return []
    return [[row[j] for row in matrix] for j in range(len(matrix[0]))]


# =============================================================================
# Part I - Analysis Features
# =============================================================================

def get_least_important_words(
    word_list: list[str], tfidf_matrix: list[list[float]]
) -> list[str]:
    """Return words whose TF-IDF score is 0 in every document of the corpus."""
    return [
        word_list[i]
        for i in range(len(tfidf_matrix))
        if sum(tfidf_matrix[i]) == 0
    ]


def get_highest_tfidf_words(
    word_list: list[str],
    tfidf_matrix: list[list[float]],
    doc_names: list[str],
    threshold: float = 0.9,
) -> tuple[list[tuple[str, float]], float, list[tuple[str, str, float]]]:
    """Identify words with the highest TF-IDF scores across the corpus and per document.

    Returns:
        overall_sorted: List of (word, total_tfidf_score) sorted descending.
        highest_cell_score: Maximum single-document TF-IDF value in the matrix.
        highest_cells: List of (word, document_name, score) above `threshold` * max.
    """
    overall_scores = [
        (word_list[i], sum(tfidf_matrix[i])) for i in range(len(tfidf_matrix))
    ]
    overall_scores.sort(key=lambda item: item[1], reverse=True)

    highest_cell_score = max(max(row) for row in tfidf_matrix) if tfidf_matrix else 0.0
    highest_cells = []
    for word_idx, row in enumerate(tfidf_matrix):
        for doc_idx, score in enumerate(row):
            if score >= highest_cell_score * threshold and highest_cell_score > 0:
                highest_cells.append((word_list[word_idx], doc_names[doc_idx], score))

    highest_cells.sort(key=lambda item: item[2], reverse=True)
    return overall_scores, highest_cell_score, highest_cells


def get_most_frequent_words_by_president(
    president_name: str,
    tf_per_doc: list[tuple[str, dict[str, int]]],
    top_n: int = 10,
) -> list[tuple[str, int]]:
    """Return the top_n most frequent non-stop words used by a given president."""
    combined_tf: dict[str, int] = {}
    for doc_name, doc_tf in tf_per_doc:
        if president_name.lower() in doc_name.lower():
            for word, count in doc_tf.items():
                combined_tf[word] = combined_tf.get(word, 0) + count

    sorted_words = sorted(combined_tf.items(), key=itemgetter(1), reverse=True)
    return sorted_words[:top_n]


def get_presidents_mentioning_word(
    target_word: str, tf_per_doc: list[tuple[str, dict[str, int]]]
) -> dict[str, int]:
    """Return a dict of {president_last_name: total_occurrences} sorted descending."""
    counts: dict[str, int] = {}
    target = target_word.lower()
    for doc_name, doc_tf in tf_per_doc:
        appearances = doc_tf.get(target, 0)
        if appearances > 0:
            president = get_president_name_from_cleaned_filename(doc_name)
            counts[president] = counts.get(president, 0) + appearances

    return dict(sorted(counts.items(), key=itemgetter(1), reverse=True))


def identify_files_with_words(
    words: list[str], tf_per_doc: list[tuple[str, dict[str, int]]]
) -> list[str]:
    """Return filenames containing at least one occurrence of any word in `words`."""
    matching_files = []
    for word in words:
        w_lower = word.lower()
        for doc_name, doc_tf in tf_per_doc:
            if doc_tf.get(w_lower, 0) > 0:
                matching_files.append(doc_name)
    return matching_files


def get_presidents_discussing_climate_and_ecology(
    tf_per_doc: list[tuple[str, dict[str, int]]]
) -> tuple[set[str], set[str], set[str]]:
    """Return sets of presidents who discussed climate, ecology, and both."""
    climate_files = identify_files_with_words(["climat", "climatique"], tf_per_doc)
    ecology_files = identify_files_with_words(["écologie", "écologique"], tf_per_doc)

    climate_presidents = {
        get_president_name_from_cleaned_filename(f) for f in climate_files
    }
    ecology_presidents = {
        get_president_name_from_cleaned_filename(f) for f in ecology_files
    }
    both_presidents = climate_presidents.intersection(ecology_presidents)

    return climate_presidents, ecology_presidents, both_presidents


# =============================================================================
# Part II - Chatbot (Similarity & Automatic Response Generation)
# =============================================================================

def tokenise_question(question: str, stop_words: set[str]) -> list[str]:
    """Apply the same preprocessing as the corpus to a user question."""
    return tokenize(question, stop_words)


def find_question_words_in_corpus(
    question: str, word_list: list[str], stop_words: set[str]
) -> list[str]:
    """Return question tokens that exist in the corpus vocabulary."""
    vocabulary = set(word_list)
    question_words = tokenise_question(question, stop_words)
    return [word for word in question_words if word in vocabulary]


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


def find_most_relevant_document(
    doc_vectors: list[list[float]],
    question_vector: list[float],
    doc_names: list[str],
) -> tuple[str | None, float]:
    """Find the document with the highest cosine similarity to the question vector.

    Args:
        doc_vectors: Transposed TF-IDF matrix (N rows x M columns).
        question_vector: Question TF-IDF vector (length M).
        doc_names: List of N cleaned document filenames.

    Returns:
        Tuple of (best_cleaned_filename or None, best_similarity_score).
    """
    best_doc = None
    best_score = 0.0

    for doc_name, doc_vec in zip(doc_names, doc_vectors):
        score = cosine_similarity(question_vector, doc_vec)
        if score > best_score:
            best_score = score
            best_doc = doc_name

    return best_doc, best_score


def get_highest_tfidf_word_in_question(
    question_vector: list[float], word_list: list[str]
) -> tuple[str | None, float]:
    """Identify the word with the highest TF-IDF score in the question vector."""
    if not question_vector:
        return None, 0.0

    max_score = max(question_vector)
    if max_score <= 0.0:
        return None, 0.0

    best_index = question_vector.index(max_score)
    return word_list[best_index], max_score


def extract_relevant_sentence(
    original_filename: str, target_word: str, speeches_dir: Path | str = INPUT_DIR
) -> str | None:
    """Locate the first occurrence of `target_word` in the original speech and return its sentence.

    A sentence is defined as the text between two full stops.
    """
    raw_text = read_original_speech(original_filename, speeches_dir)
    # Normalize line breaks to spaces so sentences read cleanly
    normalized_text = re.sub(r"\s+", " ", raw_text).strip()
    sentences = normalized_text.split(".")

    target_lower = target_word.lower()
    for sentence in sentences:
        cleaned_sentence = sentence.strip()
        if not cleaned_sentence:
            continue
        # Tokenize the sentence using the same cleaner so contractions/accents match reliably
        sentence_tokens = tokenize_speeches(cleaned_sentence)
        if target_lower in sentence_tokens:
            return cleaned_sentence

    return None


def refine_response(question: str, raw_sentence: str) -> str:
    """Format the generated sentence with an appropriate starter, capitalization, and final period."""
    sentence = raw_sentence.strip()
    if not sentence:
        return ""

    # Match the beginning of the question against known starters
    question_stripped = question.strip().lower()
    starter_prefix = ""
    for starter, template in QUESTION_STARTERS.items():
        if question_stripped.startswith(starter.lower()):
            starter_prefix = template
            break

    if starter_prefix:
        # Lowercase the first character of the extracted sentence if the starter flows into it
        if starter_prefix.endswith(", "):
            sentence = sentence[0].lower() + sentence[1:] if len(sentence) > 1 else sentence.lower()
        response = f"{starter_prefix}{sentence}"
    else:
        response = sentence[0].upper() + sentence[1:] if len(sentence) > 1 else sentence.upper()

    # Ensure the final response begins with a capital letter and ends with a full stop
    response = response[0].upper() + response[1:]
    if response[-1] not in ".!?":
        response += "."

    return response


def answer_question(
    question: str,
    word_list: list[str],
    doc_vectors: list[list[float]],
    idf_scores: dict[str, float],
    doc_names: list[str],
    stop_words: set[str],
    speeches_dir: Path | str = INPUT_DIR,
) -> tuple[str, str | None, str | None, float]:
    """Run the full Part II pipeline to answer a user question.

    Returns:
        Tuple of (response_text, original_filename, keyword, similarity_score).
    """
    question_vector = calculate_question_tfidf(question, word_list, idf_scores, stop_words)
    best_cleaned_doc, similarity = find_most_relevant_document(
        doc_vectors, question_vector, doc_names
    )

    if best_cleaned_doc is None or similarity == 0.0:
        return (
            "Désolé, je n'ai trouvé aucun document pertinent pour répondre à cette question.",
            None,
            None,
            0.0,
        )

    keyword, _ = get_highest_tfidf_word_in_question(question_vector, word_list)
    if keyword is None:
        return (
            "Désolé, aucun mot-clé pertinent n'a pu être identifié dans votre question.",
            None,
            None,
            similarity,
        )

    original_filename = get_original_filename_from_cleaned(best_cleaned_doc)
    raw_sentence = extract_relevant_sentence(original_filename, keyword, speeches_dir)

    if raw_sentence is None:
        return (
            f"Le document le plus pertinent est {original_filename}, mais aucune phrase contenant '{keyword}' n'a été extraite.",
            original_filename,
            keyword,
            similarity,
        )

    refined = refine_response(question, raw_sentence)
    return refined, original_filename, keyword, similarity


# =============================================================================
# Interactive Menu (Part I & Part II)
# =============================================================================

def run_part_one_menu(
    word_list: list[str],
    tfidf_matrix: list[list[float]],
    doc_names: list[str],
    tf_per_doc: list[tuple[str, dict[str, int]]],
) -> None:
    """Display and handle the Part I corpus analysis submenu."""
    while True:
        print("\n" + "=" * 60)
        print("PART I - CORPUS ANALYSIS MENU")
        print("=" * 60)
        print("1. List unique presidents (with first names)")
        print("2. Display least important words in the corpus (TF-IDF = 0)")
        print("3. Display word(s) with the highest TF-IDF score")
        print("4. Display most frequent words used by President Chirac (no stop words)")
        print("5. Display presidents who mentioned 'Nation' and who used it most")
        print("6. Display presidents who discussed climate, ecology, or both")
        print("0. Return to main menu")
        print("=" * 60)

        choice = input("Select an option (0-6): ").strip()

        if choice == "1":
            presidents = get_unique_presidents(INPUT_DIR)
            print("\nPresidents in the corpus:")
            for president in presidents:
                print(f"  - {president}")

        elif choice == "2":
            least_important = get_least_important_words(word_list, tfidf_matrix)
            print(f"\n{len(least_important)} words have a TF-IDF score of 0 in every file:")
            print(least_important)

        elif choice == "3":
            overall_scores, max_cell, highest_cells = get_highest_tfidf_words(
                word_list, tfidf_matrix, doc_names
            )
            print("\nTop 7 words with the highest overall TF-IDF score:")
            for word, score in overall_scores[:7]:
                print(f"  - {word}: {score:.4f}")

            print(f"\nHighest single-document TF-IDF score: {max_cell:.4f}")
            print("Words within 90% of the highest single-document score:")
            for word, doc_name, score in highest_cells:
                president = get_president_name_from_cleaned_filename(doc_name)
                print(f"  - '{word}' in {doc_name} (President {president}): {score:.4f}")

        elif choice == "4":
            top_chirac = get_most_frequent_words_by_president("Chirac", tf_per_doc, top_n=15)
            print("\nMost frequent words used by President Chirac (excluding stop words):")
            for word, count in top_chirac:
                print(f"  - {word}: {count}")

        elif choice == "5":
            nation_counts = get_presidents_mentioning_word("nation", tf_per_doc)
            if not nation_counts:
                print("\nNo president mentioned 'Nation'.")
            else:
                print("\nPresidents who mentioned 'Nation' (occurrences):")
                for president, count in nation_counts.items():
                    print(f"  - {get_president_full_name(president)}: {count}")
                top_president = next(iter(nation_counts))
                print(
                    f"\nPresident who used 'Nation' the most: "
                    f"{get_president_full_name(top_president)} ({nation_counts[top_president]} times)"
                )

        elif choice == "6":
            climate, ecology, both = get_presidents_discussing_climate_and_ecology(tf_per_doc)
            print("\nPresidents who discussed climate:")
            print("  ", sorted(get_president_full_name(p) for p in climate))
            print("Presidents who discussed ecology:")
            print("  ", sorted(get_president_full_name(p) for p in ecology))
            print("Presidents who discussed BOTH climate and ecology:")
            print("  ", sorted(get_president_full_name(p) for p in both))

        elif choice == "0":
            break
        else:
            print("Invalid option. Please enter a number between 0 and 6.")


def run_chatbot_mode(
    word_list: list[str],
    doc_vectors: list[list[float]],
    idf_scores: dict[str, float],
    doc_names: list[str],
    stop_words: set[str],
) -> None:
    """Interactive loop allowing the user to ask questions to the chatbot (Part II)."""
    print("\n" + "=" * 60)
    print("PART II - CHATBOT MODE")
    print("Ask a question in French about the presidential speeches.")
    print("Type 'exit' or 'quitter' to return to the main menu.")
    print("=" * 60)

    while True:
        question = input("\nYour question: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", "quitter", "0"}:
            break

        response, source_doc, keyword, similarity = answer_question(
            question, word_list, doc_vectors, idf_scores, doc_names, stop_words
        )

        if source_doc:
            print(f"[Relevant document: {source_doc} | Keyword: '{keyword}' | Similarity: {similarity:.4f}]")
        print(f"Chatbot: {response}")


def main() -> None:
    """Initialize corpus preprocessing, compute TF-IDF structures, and launch the main menu."""
    if not INPUT_DIR.exists():
        print(f"Error: Input directory '{INPUT_DIR}' was not found.")
        print("Make sure the 'speeches' folder is in the same directory as main.py.")
        return

    print("Preprocessing speeches and building TF-IDF matrix...")
    stop_words = load_stop_words(STOP_WORDS_PATH)
    preprocess_corpus(INPUT_DIR, OUTPUT_DIR)

    word_list, tfidf_matrix, idf_scores, doc_names = calculate_tfidf(OUTPUT_DIR, stop_words)
    doc_vectors = transpose(tfidf_matrix)  # N rows (documents) x M columns (words)
    tf_per_doc = tf_for_each_document(OUTPUT_DIR, stop_words)

    print(
        f"Ready! Loaded {len(doc_names)} speeches and {len(word_list)} unique words "
        f"(excluding stop words)."
    )

    while True:
        print("\n" + "=" * 60)
        print("MY FIRST CHATBOT - MAIN MENU")
        print("=" * 60)
        print("1. Access Part I features (Corpus Analysis)")
        print("2. Enter Chatbot mode (Part II)")
        print("0. Exit")
        print("=" * 60)

        choice = input("Select an option (0-2): ").strip()

        if choice == "1":
            run_part_one_menu(word_list, tfidf_matrix, doc_names, tf_per_doc)
        elif choice == "2":
            run_chatbot_mode(word_list, doc_vectors, idf_scores, doc_names, stop_words)
        elif choice == "0":
            print("Goodbye!")
            break
        else:
            print("Invalid option. Please enter 0, 1, or 2.")


if __name__ == "__main__":
    main()
