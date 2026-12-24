import unittest

from main import TestLLM, data as DEMO_DATA


class TestLLMTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.model = TestLLM()
        self.model.train(DEMO_DATA)

    def test_counts_after_kot(self) -> None:
        self.assertEqual(
            dict(self.model.ngram_counts["кот"]),
            {"спит": 3, "ест": 2, "играет": 2, "гуляет": 2, "смотрит": 1},
        )

    def test_predicts_most_frequent_next_word(self) -> None:
        self.assertEqual(self.model.predict_next_word("кот"), "спит")

    def test_predicts_second_context(self) -> None:
        # После «спит»: «на» встречается 2 раза, «в» — 1 раз.
        self.assertEqual(self.model.predict_next_word("спит"), "на")

    def test_unknown_word(self) -> None:
        self.assertEqual(
            self.model.predict_next_word("собака"),
            "Слово не найдено в обучающей выборке.",
        )

    def test_no_pairs_between_sentences(self) -> None:
        # Последнее слово предложения не должно образовывать пару с первым словом следующего.
        self.assertNotIn("диване", self.model.ngram_counts)
        self.assertNotIn("рыбу", self.model.ngram_counts)

    def test_train_data_is_saved(self) -> None:
        self.assertEqual(self.model.train_data, DEMO_DATA)

    def test_train_data_is_copied(self) -> None:
        source = ["a b"]
        model = TestLLM()
        model.train(source)
        source.append("a c")
        self.assertEqual(model.train_data, ["a b"])
        self.assertEqual(model.predict_next_word("a"), "b")

    def test_retraining_resets_previous_state(self) -> None:
        model = TestLLM()
        model.train(["a b", "a c", "a b"])
        self.assertEqual(model.predict_next_word("a"), "b")

        model.train(["x y", "x y", "x z"])
        self.assertEqual(model.predict_next_word("a"), "Слово не найдено в обучающей выборке.")
        self.assertEqual(model.predict_next_word("x"), "y")
        self.assertEqual(model.train_data, ["x y", "x y", "x z"])

    def test_empty_dataset(self) -> None:
        model = TestLLM()
        model.train([])
        self.assertEqual(model.train_data, [])
        self.assertEqual(model.predict_next_word("кот"), "Слово не найдено в обучающей выборке.")

    def test_extra_whitespace_and_empty_sentences(self) -> None:
        model = TestLLM()
        model.train(["  кот   спит  ", "", "   "])
        self.assertEqual(model.predict_next_word("кот"), "спит")


if __name__ == "__main__":
    unittest.main()
