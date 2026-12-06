"""
TextRank summarizer starter
"""

# pylint:disable=unused-variable, unused-import, duplicate-code


from lab_4_summarization_textrank.main import (
    SentencePreprocessor,
    SentenceEncoder,
    TextGraph,
    NaiveSummarizer,
    TextRankSummarizer,
)


def main() -> None:
    """
    Launches an implementation.

    In any case returns, None is returned
    """
    with open(
        "lab_4_summarization_textrank/assets/article_701.txt", "r", encoding="utf-8"
    ) as text_file:
        text = text_file.read()
    with open(
        "lab_4_summarization_textrank/assets/stop_words.txt", "r", encoding="utf-8"
    ) as text_file:
        stop_words = tuple(text_file.read().split("\n"))
    punctuation = ('.', ',', '!', '?', ';', ':', '-', '—', '"', "'", '(', ')')
    preprocessor = SentencePreprocessor(stop_words, punctuation)
    sentences = preprocessor.get_sentences(text)
    encoder = SentenceEncoder()
    encoder.encode_sentences(sentences)
    graph = TextGraph()
    graph.build(sentences)
    naive_summarizer = NaiveSummarizer(graph)
    text_rank_summarizer = TextRankSummarizer(graph)
    text_rank_summarizer.train()
    summarizers = (naive_summarizer, text_rank_summarizer)
    n_sentences = min(5, len(graph))
    result_parts = []
    for summarizer in summarizers:
        summary = summarizer.summarize(n_sentences)
        result_parts.append(f"=== {summarizer.__class__.__name__} ===\n{summary}")
    result = "\n\n".join(result_parts)
    print(result)
    assert result


if __name__ == "__main__":
    main()





