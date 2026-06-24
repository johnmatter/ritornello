import numpy as np
import pytest

from ritornello import World, noise


def test_field_with_ndarray():
    w = World(8, 8).field("a", np.ones((8, 8)))
    assert "a" in w.fields
    assert np.array_equal(w.fields["a"], np.ones((8, 8)))


def test_field_with_callable_receives_world():
    captured = {}

    def gen(world):
        captured["w"] = world
        return np.zeros(world.shape)

    w0 = World(8, 8)
    w1 = w0.field("z", gen)
    assert captured["w"] is w0
    assert np.array_equal(w1.fields["z"], np.zeros((8, 8)))


def test_field_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape"):
        World(8, 8).field("a", np.zeros((4, 4)))


def test_field_bad_generator_type_raises():
    with pytest.raises(TypeError):
        World(8, 8).field("a", "not a generator")


def test_field_advances_spawn_counter():
    w0 = World(8, 8)
    w1 = w0.field("a", np.zeros((8, 8)))
    assert w1.spawn_counter == w0.spawn_counter + 1


def test_field_chain_is_immutable():
    w0 = World(8, 8)
    w1 = w0.field("a", np.zeros((8, 8)))
    w2 = w1.field("b", np.ones((8, 8)))
    assert "a" not in w0.fields
    assert "b" not in w1.fields
    assert {"a", "b"} <= set(w2.fields.keys())


def test_fill_defaults_to_terrain():
    w = World(4, 4).fill("wall")
    assert "terrain" in w.fields
    assert w.fields["terrain"][0, 0] == "wall"
    assert w.fields["terrain"].shape == (4, 4)


def test_fill_named():
    w = World(3, 3).fill(0.0, name="elevation")
    assert "elevation" in w.fields
    assert np.array_equal(w.fields["elevation"], np.zeros((3, 3)))


def test_noise_const():
    w = World(5, 5).field("v", noise.const(0.42))
    assert np.allclose(w.fields["v"], 0.42)


def test_noise_fbm_shape():
    w = World(32, 24, seed=1).field("elev", noise.fbm(octaves=3, scale=20))
    assert w.fields["elev"].shape == (32, 24)


def test_noise_fbm_is_deterministic_under_seed():
    a = World(32, 32, seed=7).field("e", noise.fbm(octaves=4, scale=15))
    b = World(32, 32, seed=7).field("e", noise.fbm(octaves=4, scale=15))
    assert np.allclose(a.fields["e"], b.fields["e"])


def test_noise_fbm_differs_across_seeds():
    a = World(32, 32, seed=1).field("e", noise.fbm(octaves=4, scale=15))
    b = World(32, 32, seed=2).field("e", noise.fbm(octaves=4, scale=15))
    assert not np.allclose(a.fields["e"], b.fields["e"])


def test_noise_fbm_seed_offset_yields_independent_field():
    a = World(32, 32, seed=1).field("e", noise.fbm(octaves=4, scale=15))
    b = World(32, 32, seed=1).field("e", noise.fbm(octaves=4, scale=15, seed_offset=99))
    assert not np.allclose(a.fields["e"], b.fields["e"])


def test_noise_fbm_normalized_range():
    w = World(64, 64, seed=5).field("e", noise.fbm(octaves=5, scale=30))
    arr = w.fields["e"]
    # fbm sums normalized octaves and divides by amp_sum; values should sit in roughly [-1, 1].
    assert arr.min() >= -1.5
    assert arr.max() <= 1.5
