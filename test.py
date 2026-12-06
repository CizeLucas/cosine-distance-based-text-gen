import main

# 1. Carrega o corpus real
corpus = main.build_corpus("Presidential speeches", main.SPEECHES_DIR, main.CLEANED_DIR)

# 2. Lista de perguntas em francês para testar
perguntas = [
    "Peux-tu me dire comment une nation peut prendre soin du climat ?",
    "Pourquoi l'écologie est importante pour la France ?",
    "Quel est le rôle de la République ?",
    "Palavra que nao existe xyz123",
]

for pergunta in perguntas:
    print(main.find_question_words_in_corpus(pergunta, corpus["vocabulary"], main.STOP_WORDS))
    q_vec = main.calculate_question_tfidf(
        pergunta,
        corpus["vocabulary"],
        corpus["idf"],
        main.STOP_WORDS,
    )
    cleaned_doc = main.find_most_relevant_document(corpus, q_vec, corpus["file_names"])
    raw_doc = main.raw_file_name(cleaned_doc) if cleaned_doc else None
    word = main.get_highest_tfidf_word_in_question(q_vec, corpus["vocabulary"])
    sentence = main.get_sentence_with_highest_word_tfidf(raw_doc, word, main.SPEECHES_DIR )

    print(f"Pergunta: {pergunta}")
    print(f"  -> Cleaned:  {cleaned_doc}")
    print(f"  -> Original: {raw_doc}\n")
    print(sentence)