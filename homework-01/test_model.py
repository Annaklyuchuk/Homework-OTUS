import unittest

from model import TestLLM, data


class TestFrequencyModel(unittest.TestCase):
    def test_training_counts_and_prediction(self):
        model = TestLLM()
        model.train(data)
        self.assertEqual(model.train_data, data)
        self.assertEqual(
            dict(model.ngram_counts["кот"]),
            {"спит": 3, "ест": 2, "играет": 2, "гуляет": 2, "смотрит": 1},
        )
        self.assertEqual(model.predict_next_word("кот"), "спит")
        self.assertEqual(model.predict_next_word("спит"), "на")

    def test_phrases_are_independent(self):
        model = TestLLM()
        model.train(["кот спит", "пёс бежит"])
        self.assertNotIn("спит", model.ngram_counts)
        self.assertNotIn("бежит", model.ngram_counts)

    def test_empty_phrases_and_whitespace(self):
        model = TestLLM()
        model.train(["", "   ", "кот", "  кот\tспит  "])
        self.assertEqual(dict(model.ngram_counts["кот"]), {"спит": 1})

    def test_repeated_training_and_tie(self):
        model = TestLLM()
        model.train(["кот спит", "кот ест"])
        self.assertEqual(model.predict_next_word("кот"), "спит")
        model.train(["кот ест"])
        self.assertEqual(model.predict_next_word("кот"), "ест")
        self.assertEqual(len(model.train_data), 3)

    def test_unknown_word_does_not_change_model(self):
        model = TestLLM()
        self.assertEqual(
            model.predict_next_word("собака"),
            "Слово не найдено в обучающей выборке.",
        )
        self.assertEqual(len(model.ngram_counts), 0)


if __name__ == "__main__":
    unittest.main()
