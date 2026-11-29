import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from detector_labels import get_ai_idx, get_ai_idx_for_model


class DetectorLabelTests(unittest.TestCase):
    def test_finds_ai_label_at_nonzero_index(self):
        self.assertEqual(get_ai_idx({"0": "Human", "1": "AI"}), 1)

    def test_normalizes_chatgpt_generated_label(self):
        self.assertEqual(get_ai_idx({0: "Real", 1: "ChatGPT-generated"}), 1)

    def test_refuses_generic_labels(self):
        with self.assertRaisesRegex(ValueError, "refusing to guess"):
            get_ai_idx({0: "LABEL_0", 1: "LABEL_1"})

    def test_refuses_multiple_possible_ai_labels(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            get_ai_idx({0: "AI", 1: "Fake"})

    def test_coai_override_is_index_one(self):
        self.assertEqual(
            get_ai_idx_for_model(
                "coai/roberta-ai-detector-v2",
                {0: "LABEL_0", 1: "LABEL_1"},
            ),
            1,
        )

    def test_coai_override_requires_index_in_model_labels(self):
        with self.assertRaisesRegex(ValueError, "not present in labels"):
            get_ai_idx_for_model("coai/roberta-ai-detector-v2", {0: "LABEL_0"})

    def test_unverified_model_still_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "refusing to guess"):
            get_ai_idx_for_model("unknown/model", {0: "LABEL_0", 1: "LABEL_1"})


if __name__ == "__main__":
    unittest.main()
