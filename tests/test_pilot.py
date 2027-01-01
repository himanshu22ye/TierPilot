import pytest

from inferpilot.data import split_rows
from inferpilot.inference import validate
from inferpilot.pilot import oracle
from inferpilot.scoring import parse_answer


@pytest.mark.parametrize("text, expected", [
    ("Steps: 3 + 4\nFinal answer: 7", "7"),
    ("#### -1,234.50", "-2469/2"), ("Answer: +.25", "1/4"),
    ("\u22126 / 8", "-3/4"), ("$2,000.", "2000"), ("0", "0"),
    ("", None), ("1 or 2", None), ("3/0", None), ("1,22", None),
    ("Final answer: 1\nFinal answer: 2", None), ("3.1.4", None),
    ("Final answer: 12 apples", "12"), ("2 + 2 = 4", None),
])
def test_parser(text, expected):
    assert parse_answer(text) == expected


def test_reserve_splits():
    rows = [{"question": f"Problem {i}", "answer": "work\n#### 0"} for i in range(14)]
    train = rows[:12] + [dict(question="  PROBLEM   12 ", answer="#### 1"), rows[0]]
    result = split_rows(train, rows[12:], 42, (8, 3, 4, 1))
    splits, excluded, questions, refs = result
    assert result == split_rows(train, rows[12:], 42, (8, 3, 4, 1))
    assert excluded == {"train-12": "test-0", "train-13": "train-0"}
    assert len(set(splits["train"] + splits["validation"] + splits["test"])) == 13
    assert splits["pilot"] == splits["train"][:4]
    assert set(splits["fallback"]) <= set(splits["test"])
    assert all(set(q) == {"dataset", "question_id", "question", "split"} for q in questions)
    assert len(refs) == len(questions)
    with pytest.raises(ValueError, match="Insufficient"):
        split_rows(train, rows[12:], 42)


def test_resume_preserves_parse_failure():
    row = dict(dataset="gsm8k", question_id="train-4", generation_type="verify", config_id="a",
               text="", parsed=None, parse_failed=True, truncated=True, input_tokens=23,
               output_tokens=256, seconds=1, mean_logprob=-0.4, parameters=500)
    validate(row, "train-4", "verify", "a")
    with pytest.raises(ValueError, match="incompatible"):
        validate(row, "train-4", "verify", "b")
    with pytest.raises(ValueError, match="statistics"):
        validate(dict(row, mean_logprob=float("nan")), "train-4", "verify", "a")


def test_oracle_chooses_cheapest_upgrade():
    pairs = [((2, True), (10, False)), ((2, False), (10, True)), ((2, False), (5, True))]
    result = oracle(pairs)
    assert result["max_accuracy"] == 1
    assert result["min_cost_ratio_at_large_accuracy"] == 9 / 25


@pytest.mark.parametrize("text, expected", [
    (r"Therefore, she sold \(\boxed{124}\) square feet.", "124"),
    ("Final answer:\n\\[\n\\boxed{10}\n\\]", "10"),
    (r"The answer is $\boxed{25}$.", "25"),
    ("Final answer: <number> = $1,600.00.", "1600"),
    ("<number>8.</number>", "8"),
    ("**Final answer: 10**", "10"),
    ("Therefore, he has 3 boxes.", "3"),
    (r"\boxed{2} or \boxed{3}", None),
    (r"\boxed{2} or 3", None),
    (r"\boxed{2} but the final answer is 3", None),
    ("Final answer: 2 + 2 = 4", None),
    ("Therefore, he has 3 or 4 boxes.", None),
    ("Final answer: 4\nMore work\n5", None),
    ("The final answer is <number> miles.", None),
])
def test_model_formats(text, expected):
    assert parse_answer(text) == expected


def test_token_limit_requires_closed_answer():
    assert parse_answer("Steps\n6.", truncated=True) is None
    assert parse_answer("Final answer: 62", truncated=True) is None
    assert parse_answer(r"\boxed{62", truncated=True) is None
    assert parse_answer(r"\boxed{62}", truncated=True) == "62"


def test_preview_uses_same_parser_and_counts_missing():
    from inferpilot.pilot import preview_stats, reparse

    rows = [
        dict(question_id="a", text=r"\boxed{7}", truncated=False, parsed=None),
        dict(question_id="b", text="Final answer: 3", truncated=True, parsed="3"),
    ]
    for row in rows:
        row.update(input_tokens=5, output_tokens=10, seconds=2, parameters=100)
        reparse(row)
    refs = {"a": "7", "b": "3"}
    stats = preview_stats(rows, refs)
    assert stats == dict(correct=1, missing=1, truncated=1, mean_tokens=10,
                         seconds=4, mean_cost=1500)
    with pytest.raises(ValueError, match="duplicate"):
        preview_stats([rows[0], rows[0]], refs)


@pytest.mark.parametrize("text, expected", [
    ("Final answer: - 12", "-12"),
    (r"\boxed{- 3/4}", "-3/4"),
    ("Final answer: 10 minus five", None),
    ("Final answer: 3 plus two", None),
    ("Final answer: negative 4", None),
    ("Therefore, the number of times is 7.", "7"),
    ("Therefore, she did 35 push-ups.", "35"),
])
def test_signed_and_ambiguous_answers(text, expected):
    assert parse_answer(text) == expected


@pytest.mark.parametrize("tokens, eos, expected", [
    ([3, 4, 9, 0, 0], 9, (3, True)),
    ([3, 8, 9, 9], [8, 9], (2, True)),
    ([3, 4, 5], 9, (3, False)),
    ([9, 9], 9, (1, True)),
])
def test_batch_output_length(tokens, eos, expected):
    from inferpilot.inference import output_length

    assert output_length(tokens, eos) == expected
