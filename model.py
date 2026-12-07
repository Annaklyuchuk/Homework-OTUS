"""Частотная модель предсказания следующего слова. Python 3.9+."""

from collections import defaultdict


class TestLLM:
    def __init__(self):
        self.ngram_counts: defaultdict[str, defaultdict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.train_data: list[str] = []

    def train(self, data: list[str]) -> None:
        """Добавить фразы в выборку и подсчитать соседние пары слов.

        Повторный вызов дополняет обучение. Регистр слов сохраняется.
        Пары между разными фразами не создаются.
        """
        # Копия также позволяет безопасно передать self.train_data.
        phrases = list(data)
        self.train_data.extend(phrases)

        for phrase in phrases:
            words = phrase.split()
            for start_word, next_word in zip(words, words[1:]):
                self.ngram_counts[start_word][next_word] += 1

    def predict_next_word(self, start_word: str) -> str:
        if start_word not in self.ngram_counts:
            return "Слово не найдено в обучающей выборке."

        next_words: defaultdict[str, int] = self.ngram_counts[start_word]

        if not next_words:
            return "Нет данных для предсказания."

        # При равных частотах выбирается первое встретившееся слово.
        most_frequent: str = max(next_words, key=next_words.get)
        return most_frequent


data: list[str] = [
    "кот спит на диване",
    "кот ест рыбу",
    "кот играет с мячом",
    "кот спит на окне",
    "кот гуляет по улице",
    "кот ест молоко",
    "кот играет с мышкой",
    "кот спит в коробке",
    "кот смотрит в окно",
    "кот гуляет в парке",
]


if __name__ == "__main__":
    test_llm_model = TestLLM()
    test_llm_model.train(data)

    test_word = "кот"
    prediction_word = test_llm_model.predict_next_word(test_word)

    print(f"Входное слово: '{test_word}'")
    print(f"Предсказанное следующее слово: '{prediction_word}'")
