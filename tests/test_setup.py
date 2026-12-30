from pathlib import Path

import gymnasium as gym
import pytest
import yaml


@pytest.fixture
def lake():
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)
    yield env
    env.close()


@pytest.mark.parametrize(
    "moves, final_tile, expected_reward",
    [("DDRDRR", 15, 1), ("DR", 5, 0)],
    ids=["goal", "hole"],
)
def test_episode(lake, moves, final_tile, expected_reward):
    path = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    tile, _ = lake.reset(seed=config["seed"])
    assert tile == 0

    actions = {"D": 1, "R": 2}
    total = 0
    for step, move in enumerate(moves, start=1):
        tile, reward, terminated, truncated, _ = lake.step(actions[move])
        total += reward
        assert not truncated
        assert terminated == (step == len(moves))

    assert tile == final_tile
    assert total == expected_reward
