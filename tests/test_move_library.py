# test_move_library.py — Move library tests
#
# Tests all 36 pre-built moves, African dance primitives, move catalog,
# and move factory functions.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import pytest
from dance_robot.dance.move_library import (
    ALL_MOVES,
    get_move,
    list_moves,
    body_sway_right,
    body_sway_left,
    body_bounce_up,
    body_bounce_down,
    body_lean_forward,
    body_lean_back,
    body_wiggle,
    leg_lift_front_left,
    leg_lift_front_right,
    leg_lift_mid_left,
    leg_lift_mid_right,
    leg_lift_rear_left,
    leg_lift_rear_right,
    leg_wave_front_right,
    leg_wave_front_left,
    leg_tap_front_left,
    leg_tap_front_right,
    arms_up,
    arms_out_left,
    arms_out_right,
    arms_crossed,
    pose_standing,
    pose_tall,
    pose_crouch,
    pose_twist_left,
    pose_twist_right,
    spin_right,
    spin_left,
    bob_and_weave,
    azonto_shoulder,
    gwara_gwara,
    shaku_shaku,
    alkayida,
    zanku,
    amapiano_stomp,
    soukous_sway,
)


class TestMoveLibrary:
    """All 36 moves are valid."""

    def test_all_moves_have_18_angles(self):
        for name, factory in ALL_MOVES.items():
            move = factory()
            assert len(move.angles) == 18, f"{name} has {len(move.angles)} angles"

    def test_all_angles_in_range(self):
        for name, factory in ALL_MOVES.items():
            move = factory()
            for i, angle in enumerate(move.angles):
                assert 0 <= angle <= 180, f"{name} angle[{i}]={angle} out of range"

    def test_all_moves_have_name(self):
        for name, factory in ALL_MOVES.items():
            move = factory()
            assert move.name, f"Move {name} has empty name"

    def test_all_moves_have_beats(self):
        for name, factory in ALL_MOVES.items():
            move = factory()
            assert move.beats > 0, f"{name} has {move.beats} beats"

    def test_all_moves_have_feet_on_ground(self):
        for name, factory in ALL_MOVES.items():
            move = factory()
            assert 0 <= move.feet_on_ground <= 6, f"{name} has {move.feet_on_ground} feet"

    def test_get_move_returns_valid_move(self):
        move = get_move("sway_right", beats=2)
        assert move.name == "sway_right"
        assert move.beats == 2
        assert len(move.angles) == 18

    def test_get_move_unknown_raises_keyerror(self):
        with pytest.raises(KeyError):
            get_move("nonexistent_move")

    def test_list_moves_returns_all(self):
        moves = list_moves()
        assert len(moves) == len(ALL_MOVES)
        assert "sway_right" in moves
        assert "azonto_shoulder" in moves


class TestBodyMoves:
    """Body moves (all 6 feet on ground)."""

    def test_sway_right(self):
        move = body_sway_right()
        assert move.feet_on_ground == 6
        assert move.name == "sway_right"

    def test_sway_left(self):
        move = body_sway_left()
        assert move.feet_on_ground == 6

    def test_bounce_up(self):
        move = body_bounce_up()
        assert move.feet_on_ground == 6
        assert move.height_change > 0

    def test_bounce_down(self):
        move = body_bounce_down()
        assert move.feet_on_ground == 6
        assert move.height_change < 0

    def test_lean_forward(self):
        move = body_lean_forward()
        assert move.feet_on_ground == 6

    def test_lean_back(self):
        move = body_lean_back()
        assert move.feet_on_ground == 6

    def test_wiggle(self):
        move = body_wiggle()
        assert move.feet_on_ground == 6
        assert move.beats == 2


class TestLegMoves:
    """Leg moves (5 feet on ground)."""

    def test_leg_lifts_have_5_feet(self):
        for factory in [leg_lift_front_left, leg_lift_front_right,
                        leg_lift_mid_left, leg_lift_mid_right,
                        leg_lift_rear_left, leg_lift_rear_right]:
            move = factory()
            assert move.feet_on_ground == 5, f"{move.name} has {move.feet_on_ground}"

    def test_leg_waves_have_5_feet(self):
        for factory in [leg_wave_front_right, leg_wave_front_left]:
            move = factory()
            assert move.feet_on_ground == 5

    def test_leg_taps_have_5_feet(self):
        for factory in [leg_tap_front_left, leg_tap_front_right]:
            move = factory()
            assert move.feet_on_ground == 5


class TestArmMoves:
    """Arm-like moves (4-5 feet on ground)."""

    def test_arms_up(self):
        move = arms_up()
        assert move.feet_on_ground == 4

    def test_arms_out(self):
        for factory in [arms_out_left, arms_out_right]:
            move = factory()
            assert move.feet_on_ground == 5

    def test_arms_crossed(self):
        move = arms_crossed()
        assert move.feet_on_ground == 4


class TestPoses:
    """Static poses."""

    def test_standing(self):
        move = pose_standing()
        assert move.angles == [90.0] * 18

    def test_tall(self):
        move = pose_tall()
        assert move.height_change > 0

    def test_crouch(self):
        move = pose_crouch()
        assert move.height_change < 0

    def test_twists(self):
        for factory in [pose_twist_left, pose_twist_right]:
            move = factory()
            assert move.feet_on_ground == 6


class TestCombos:
    """Multi-beat combo moves."""

    def test_spins(self):
        for factory in [spin_right, spin_left]:
            move = factory()
            assert move.beats == 4
            assert move.feet_on_ground == 6

    def test_bob_and_weave(self):
        move = bob_and_weave()
        assert move.beats == 4
        assert move.feet_on_ground == 6


class TestAfricanPrimitives:
    """African dance primitives."""

    def test_azonto_shoulder(self):
        move = azonto_shoulder()
        assert len(move.angles) == 18
        assert "azonto" in move.name.lower()

    def test_gwara_gwara(self):
        move = gwara_gwara()
        assert len(move.angles) == 18
        assert "gwara" in move.name.lower()

    def test_shaku_shaku(self):
        move = shaku_shaku()
        assert len(move.angles) == 18
        assert "shaku" in move.name.lower()

    def test_alkayida(self):
        move = alkayida()
        assert len(move.angles) == 18

    def test_zanku(self):
        move = zanku()
        assert len(move.angles) == 18

    def test_amapiano_stomp(self):
        move = amapiano_stomp()
        assert len(move.angles) == 18

    def test_soukous_sway(self):
        move = soukous_sway()
        assert len(move.angles) == 18

    def test_african_primitives_have_style_tags(self):
        """African moves should have style_tags for genre classification."""
        african_moves = [
            azonto_shoulder, gwara_gwara, shaku_shaku,
            alkayida, zanku, amapiano_stomp, soukous_sway,
        ]
        for factory in african_moves:
            move = factory()
            assert hasattr(move, 'style_tags'), f"{move.name} missing style_tags"
            assert len(move.style_tags) > 0, f"{move.name} has empty style_tags"
