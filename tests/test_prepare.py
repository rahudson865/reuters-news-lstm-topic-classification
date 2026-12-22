import unittest
import numpy as np
from prepare import GROUPS, THEMES, THEME_MAP, group_labels, pad_sequences


class TestPreparation(unittest.TestCase):
    def test_groups_cover_all_original_labels_once(self):
        labels = [label for group in GROUPS for label in group]
        self.assertEqual(sorted(labels), list(range(46)))
        self.assertEqual(len(THEMES), 5)

    def test_mapping(self):
        np.testing.assert_array_equal(group_labels([3, 4, 8, 0, 7]), [0, 1, 2, 3, 4])
        self.assertEqual(len(THEME_MAP), 46)

    def test_padding_and_truncation(self):
        actual = pad_sequences([[1, 9], [1, 2, 3, 4], []], max_length=3)
        np.testing.assert_array_equal(actual, [[0, 1, 9], [2, 3, 4], [0, 0, 0]])

    def test_invalid_tokens(self):
        with self.assertRaises(ValueError):
            pad_sequences([[5000]])

    def test_invalid_length(self):
        with self.assertRaises(ValueError):
            pad_sequences([[1]], max_length=0)


if __name__ == "__main__":
    unittest.main()
