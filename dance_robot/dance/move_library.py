# move_library.py — Pre-built dance moves for the 18DOF hexapod
#
# This library contains safe, pre-tested dance moves that can be used
# to build dance routines. Each move is a DanceMove object with 18 servo
# angles that have been verified safe by the dance safety governor.
#
# Moves are organized by category:
#   - BODY: Body sways, leans, bounces, wiggles (all 6 feet stay down)
#   - LEGS: Individual leg lifts, waves, taps (5 feet stay down)
#   - ARMS: Front leg gestures like waving arms (4-5 feet down)
#   - POSES: Static poses (standing, tall, crouch, twist)
#   - COMBOS: Multi-beat combination moves (spin, bob_weave)
#   - AFRICAN: African dance primitives (azonto, gwara gwara, etc.)
#
# All angles are in degrees (0-180, 90 = center).
# Leg channel mapping: [leg0_coxa, leg0_femur, leg0_tibia,
#                       leg1_coxa, leg1_femur, leg1_tibia, ...]
# Legs: 0=FL (front-left), 1=ML (mid-left), 2=RL (rear-left),
#       3=RR (rear-right), 4=MR (mid-right), 5=FR (front-right)
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

from typing import Callable

from dance_robot.dance.dance_engine import DanceMove, DanceRoutine, TransitionType


# ─── Helper functions ──────────────────────────────────────────────────────


def _standing() -> list[float]:
    """All 18 servos centered — neutral standing pose.

    WHY 90° is center:
        Servos typically have a 0-180° range. 90° is the midpoint,
        which corresponds to the leg being straight down (neutral).
        Coxa at 90° = leg pointing straight ahead/behind.
        Femur at 90° = leg vertical.
        Tibia at 90° = knee straight.
    """
    return [90.0] * 18


def _with_leg(
    angles: list[float],
    leg: int,
    coxa: float,
    femur: float,
    tibia: float,
) -> list[float]:
    """Set one leg's 3 joint angles in a copy of the angles list.

    Args:
        angles: Base angles (will be copied, not modified).
        leg: Leg index (0-5).
        coxa: Coxa angle (horizontal rotation, 90=center).
        femur: Femur angle (vertical lift, 90=center, <90=up, >90=down).
        tibia: Tibia angle (knee bend, 90=center, <90=bent up, >90=extended).

    Returns:
        New list of 18 angles with the specified leg's joints set.
    """
    result = list(angles)
    result[leg * 3] = coxa
    result[leg * 3 + 1] = femur
    result[leg * 3 + 2] = tibia
    return result


def _with_legs(
    angles: list[float],
    leg_specs: list[tuple[int, float, float, float]],
) -> list[float]:
    """Set multiple legs' joint angles at once.

    Args:
        angles: Base angles.
        leg_specs: List of (leg_index, coxa, femur, tibia) tuples.

    Returns:
        New list of 18 angles with all specified legs set.
    """
    result = list(angles)
    for leg, coxa, femur, tibia in leg_specs:
        result[leg * 3] = coxa
        result[leg * 3 + 1] = femur
        result[leg * 3 + 2] = tibia
    return result


# ═════════════════════════════════════════════════════════════════════════════
# BODY MOVES (all 6 feet stay on ground — very safe, good for beginners)
# ═════════════════════════════════════════════════════════════════════════════


def body_sway_right(beats: int = 1) -> DanceMove:
    """Sway body to the right (all feet stay on ground).

    LEARNING NOTE — Body sway mechanics:
        To sway right, we lower the right-side legs (increase femur angle
        beyond 90°) and raise the left-side legs (decrease femur angle
        below 90°). This tilts the body chassis to the right while all
        six feet remain planted.
    """
    angles = _standing()
    for leg in [0, 1, 2]:  # Left legs: raise slightly
        angles[leg * 3 + 1] = 95  # Femur slightly up → body tilts right
    for leg in [3, 4, 5]:  # Right legs: lower slightly
        angles[leg * 3 + 1] = 85  # Femur slightly down
    return DanceMove(
        name="sway_right",
        angles=angles,
        beats=beats,
        transition=TransitionType.SMOOTH,
        feet_on_ground=6,
        height_change=0,
        style_tags=["body", "sway", "basic"],
    )


def body_sway_left(beats: int = 1) -> DanceMove:
    """Sway body to the left (all feet stay on ground)."""
    angles = _standing()
    for leg in [0, 1, 2]:  # Left legs: lower
        angles[leg * 3 + 1] = 85
    for leg in [3, 4, 5]:  # Right legs: raise
        angles[leg * 3 + 1] = 95
    return DanceMove(
        name="sway_left",
        angles=angles,
        beats=beats,
        transition=TransitionType.SMOOTH,
        feet_on_ground=6,
        height_change=0,
        style_tags=["body", "sway", "basic"],
    )


def body_bounce_up(beats: int = 1) -> DanceMove:
    """Bounce body up (all feet on ground, body raises).

    LEARNING NOTE — Bounce mechanics:
        To bounce up, all six femurs decrease below 90° (lifting the body).
        The bounce transition type adds an overshoot-and-settle effect
        that makes it feel springy rather than just "standing taller."
    """
    angles = _standing()
    for leg in range(6):
        angles[leg * 3 + 1] = 80  # Femur up (lift body)
    return DanceMove(
        name="bounce_up",
        angles=angles,
        beats=beats,
        transition=TransitionType.BOUNCE,
        feet_on_ground=6,
        height_change=15,
        style_tags=["body", "bounce", "basic"],
    )


def body_bounce_down(beats: int = 1) -> DanceMove:
    """Bounce body down (all feet on ground, body lowers)."""
    angles = _standing()
    for leg in range(6):
        angles[leg * 3 + 1] = 100  # Femur down (lower body)
    return DanceMove(
        name="bounce_down",
        angles=angles,
        beats=beats,
        transition=TransitionType.BOUNCE,
        feet_on_ground=6,
        height_change=-15,
        style_tags=["body", "bounce", "basic"],
    )


def body_lean_forward(beats: int = 1) -> DanceMove:
    """Lean body forward (all feet on ground).

    LEARNING NOTE — Lean mechanics:
        Leaning forward rotates all coxae forward (below 90°), which
        shifts the body's center of mass forward while keeping feet
        planted. This is a subtle move — only 5° from center.
    """
    angles = _standing()
    for leg in range(6):
        angles[leg * 3] = 85  # Coxa forward
    return DanceMove(
        name="lean_forward",
        angles=angles,
        beats=beats,
        transition=TransitionType.SMOOTH,
        feet_on_ground=6,
        style_tags=["body", "lean", "basic"],
    )


def body_lean_back(beats: int = 1) -> DanceMove:
    """Lean body backward (all feet on ground)."""
    angles = _standing()
    for leg in range(6):
        angles[leg * 3] = 95  # Coxa back
    return DanceMove(
        name="lean_back",
        angles=angles,
        beats=beats,
        transition=TransitionType.SMOOTH,
        feet_on_ground=6,
        style_tags=["body", "lean", "basic"],
    )


def body_wiggle(beats: int = 2) -> DanceMove:
    """Wiggle body side to side (small coxa oscillation).

    LEARNING NOTE — Wiggle mechanics:
        Alternating coxae forward/back on opposite sides creates a
        twisting, wiggling motion. The WAVE transition type adds
        sinusoidal oscillation during the move for extra fluidity.
    """
    angles = _standing()
    for leg in range(6):
        if leg % 2 == 0:
            angles[leg * 3] = 82  # Even legs forward
        else:
            angles[leg * 3] = 98  # Odd legs back
    return DanceMove(
        name="wiggle",
        angles=angles,
        beats=beats,
        transition=TransitionType.WAVE,
        feet_on_ground=6,
        style_tags=["body", "wiggle", "fun"],
    )


# ═════════════════════════════════════════════════════════════════════════════
# LEG MOVES (one leg lifts — 5 feet on ground — still very safe)
# ═════════════════════════════════════════════════════════════════════════════


def leg_lift_front_left(beats: int = 1) -> DanceMove:
    """Lift front-left leg up."""
    angles = _with_leg(_standing(), 0, coxa=90, femur=70, tibia=70)
    return DanceMove(
        name="lift_FL", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.SMOOTH,
        style_tags=["legs", "lift", "basic"],
    )


def leg_lift_front_right(beats: int = 1) -> DanceMove:
    """Lift front-right leg up."""
    angles = _with_leg(_standing(), 5, coxa=90, femur=70, tibia=70)
    return DanceMove(
        name="lift_FR", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.SMOOTH,
        style_tags=["legs", "lift", "basic"],
    )


def leg_lift_mid_left(beats: int = 1) -> DanceMove:
    """Lift mid-left leg up."""
    angles = _with_leg(_standing(), 1, coxa=90, femur=70, tibia=70)
    return DanceMove(
        name="lift_ML", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.SMOOTH,
        style_tags=["legs", "lift", "basic"],
    )


def leg_lift_mid_right(beats: int = 1) -> DanceMove:
    """Lift mid-right leg up."""
    angles = _with_leg(_standing(), 4, coxa=90, femur=70, tibia=70)
    return DanceMove(
        name="lift_MR", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.SMOOTH,
        style_tags=["legs", "lift", "basic"],
    )


def leg_lift_rear_left(beats: int = 1) -> DanceMove:
    """Lift rear-left leg up."""
    angles = _with_leg(_standing(), 2, coxa=90, femur=70, tibia=70)
    return DanceMove(
        name="lift_RL", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.SMOOTH,
        style_tags=["legs", "lift", "basic"],
    )


def leg_lift_rear_right(beats: int = 1) -> DanceMove:
    """Lift rear-right leg up."""
    angles = _with_leg(_standing(), 3, coxa=90, femur=70, tibia=70)
    return DanceMove(
        name="lift_RR", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.SMOOTH,
        style_tags=["legs", "lift", "basic"],
    )


def leg_wave_front_right(beats: int = 2) -> DanceMove:
    """Wave front-right leg like waving hello.

    LEARNING NOTE — Leg wave:
        The coxa rotates outward (110°) while the femur and tibia lift
        the leg up. The WAVE transition adds oscillation, making the
        leg appear to "wave." This is a crowd-pleasing move.
    """
    angles = _with_leg(_standing(), 5, coxa=110, femur=65, tibia=55)
    return DanceMove(
        name="wave_FR", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.WAVE,
        style_tags=["legs", "wave", "fun"],
    )


def leg_wave_front_left(beats: int = 2) -> DanceMove:
    """Wave front-left leg."""
    angles = _with_leg(_standing(), 0, coxa=70, femur=65, tibia=55)
    return DanceMove(
        name="wave_FL", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.WAVE,
        style_tags=["legs", "wave", "fun"],
    )


def leg_tap_front_left(beats: int = 1) -> DanceMove:
    """Tap front-left leg (quick lift and set down).

    LEARNING NOTE — Leg tap:
        A tap is a small, quick leg lift (femur=80 instead of 70 for a
        full lift). The BOUNCE transition makes it feel percussive.
        Useful for keeping rhythm without full leg lifts.
    """
    angles = _with_leg(_standing(), 0, coxa=90, femur=80, tibia=80)
    return DanceMove(
        name="tap_FL", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.BOUNCE,
        style_tags=["legs", "tap", "percussive"],
    )


def leg_tap_front_right(beats: int = 1) -> DanceMove:
    """Tap front-right leg."""
    angles = _with_leg(_standing(), 5, coxa=90, femur=80, tibia=80)
    return DanceMove(
        name="tap_FR", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.BOUNCE,
        style_tags=["legs", "tap", "percussive"],
    )


# ═════════════════════════════════════════════════════════════════════════════
# ARM-LIKE MOVES (front legs gesture like arms — 4-5 feet on ground)
# ═════════════════════════════════════════════════════════════════════════════


def arms_up(beats: int = 1) -> DanceMove:
    """Lift both front legs up like raising arms.

    LEARNING NOTE — Arms up:
        The front legs (0 and 5) act as the robot's "arms." Lifting both
        high (femur=60, tibia=50) creates a celebratory pose. Only 4 feet
        remain on ground, so this requires good balance.
    """
    angles = _standing()
    angles = _with_leg(angles, 0, coxa=90, femur=60, tibia=50)
    angles = _with_leg(angles, 5, coxa=90, femur=60, tibia=50)
    return DanceMove(
        name="arms_up", angles=angles, beats=beats,
        feet_on_ground=4, transition=TransitionType.SMOOTH,
        style_tags=["arms", "pose", "celebratory"],
    )


def arms_out_left(beats: int = 1) -> DanceMove:
    """Front-left leg out to the side like arm extended."""
    angles = _with_leg(_standing(), 0, coxa=70, femur=70, tibia=60)
    return DanceMove(
        name="arm_out_left", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.SMOOTH,
        style_tags=["arms", "point", "directional"],
    )


def arms_out_right(beats: int = 1) -> DanceMove:
    """Front-right leg out to the side."""
    angles = _with_leg(_standing(), 5, coxa=110, femur=70, tibia=60)
    return DanceMove(
        name="arm_out_right", angles=angles, beats=beats,
        feet_on_ground=5, transition=TransitionType.SMOOTH,
        style_tags=["arms", "point", "directional"],
    )


def arms_crossed(beats: int = 1) -> DanceMove:
    """Cross front legs inward (like crossing arms).

    LEARNING NOTE — Crossed arms:
        The front legs rotate inward (coxa=105 for left, coxa=75 for right)
        to cross over each other. This is a signature move in shaku shaku
        and other West African dances.
    """
    angles = _standing()
    angles = _with_leg(angles, 0, coxa=105, femur=85, tibia=85)
    angles = _with_leg(angles, 5, coxa=75, femur=85, tibia=85)
    return DanceMove(
        name="arms_crossed", angles=angles, beats=beats,
        feet_on_ground=4, transition=TransitionType.SMOOTH,
        style_tags=["arms", "cross", "shaku_shaku", "african"],
    )


# ═════════════════════════════════════════════════════════════════════════════
# POSES (static positions — good for starting/ending routines)
# ═════════════════════════════════════════════════════════════════════════════


def pose_standing(beats: int = 1) -> DanceMove:
    """Normal standing pose — all servos centered."""
    return DanceMove(
        name="standing", angles=_standing(), beats=beats,
        transition=TransitionType.SMOOTH, feet_on_ground=6,
        style_tags=["pose", "neutral", "basic"],
    )


def pose_tall(beats: int = 1) -> DanceMove:
    """Standing tall on tip-toes (all femurs and tibias up)."""
    angles = _standing()
    for leg in range(6):
        angles[leg * 3 + 1] = 75  # Femur up
        angles[leg * 3 + 2] = 75  # Tibia up
    return DanceMove(
        name="tall", angles=angles, beats=beats,
        feet_on_ground=6, height_change=20,
        style_tags=["pose", "tall", "basic"],
    )


def pose_crouch(beats: int = 1) -> DanceMove:
    """Crouching low (all femurs and tibias down)."""
    angles = _standing()
    for leg in range(6):
        angles[leg * 3 + 1] = 105  # Femur down
        angles[leg * 3 + 2] = 105  # Tibia down
    return DanceMove(
        name="crouch", angles=angles, beats=beats,
        feet_on_ground=6, height_change=-20,
        style_tags=["pose", "crouch", "basic"],
    )


def pose_twist_left(beats: int = 1) -> DanceMove:
    """Twist body to face left (coxae rotated)."""
    angles = _standing()
    for leg in range(6):
        if leg < 3:  # Left side legs
            angles[leg * 3] = 80  # Forward
        else:  # Right side legs
            angles[leg * 3] = 100  # Back
    return DanceMove(
        name="twist_left", angles=angles, beats=beats,
        feet_on_ground=6,
        style_tags=["pose", "twist", "basic"],
    )


def pose_twist_right(beats: int = 1) -> DanceMove:
    """Twist body to face right."""
    angles = _standing()
    for leg in range(6):
        if leg < 3:
            angles[leg * 3] = 100
        else:
            angles[leg * 3] = 80
    return DanceMove(
        name="twist_right", angles=angles, beats=beats,
        feet_on_ground=6,
        style_tags=["pose", "twist", "basic"],
    )


# ═════════════════════════════════════════════════════════════════════════════
# COMBO MOVES (multi-beat sequences in a single move)
# ═════════════════════════════════════════════════════════════════════════════


def spin_right(beats: int = 4) -> DanceMove:
    """Rotate body right (all feet shuffle in a circular pattern).

    LEARNING NOTE — Spin mechanics:
        A spin rotates all coxae in the same direction. The WAVE transition
        makes the rotation smooth and continuous over multiple beats.
        This is a 4-beat move — the robot gradually rotates over 4 beats.
    """
    angles = _standing()
    for leg in range(6):
        angles[leg * 3] = 95  # All coxae rotate right
    return DanceMove(
        name="spin_right", angles=angles, beats=beats,
        transition=TransitionType.WAVE, feet_on_ground=6,
        style_tags=["combo", "spin", "flashy"],
    )


def spin_left(beats: int = 4) -> DanceMove:
    """Rotate body left (all feet shuffle)."""
    angles = _standing()
    for leg in range(6):
        angles[leg * 3] = 85  # All coxae rotate left
    return DanceMove(
        name="spin_left", angles=angles, beats=beats,
        transition=TransitionType.WAVE, feet_on_ground=6,
        style_tags=["combo", "spin", "flashy"],
    )


def bob_and_weave(beats: int = 4) -> DanceMove:
    """Bob up and down while swaying (boxing-style).

    LEARNING NOTE — Bob and weave:
        Combines vertical bobbing (all femurs up) with lateral sway.
        The BOUNCE transition adds springiness. This is a 4-beat combo
        that looks like a boxer dodging punches.
    """
    angles = _standing()
    for leg in range(6):
        angles[leg * 3 + 1] = 85  # All femurs slightly up
    # Add slight asymmetry for the "weave"
    angles[0 * 3] = 85  # FL coxa forward
    angles[5 * 3] = 95  # FR coxa back
    return DanceMove(
        name="bob_weave", angles=angles, beats=beats,
        transition=TransitionType.BOUNCE, feet_on_ground=6,
        height_change=10,
        style_tags=["combo", "bob_weave", "flashy"],
    )


# ═════════════════════════════════════════════════════════════════════════════
# AFRICAN DANCE PRIMITIVES
# ═════════════════════════════════════════════════════════════════════════════
#
# These moves are inspired by popular African dance styles. Each primitive
# captures the essence of a specific dance move, adapted for the hexapod's
# 18DOF body. The mappings are:
#
#   Human movement          →  Hexapod equivalent
#   ─────────────────────────────────────────────────
#   Shoulder isolation      →  Coxa oscillation (front legs)
#   Leg kick                →  Femur rapid lift + tibia extension
#   Arm swing               →  Front leg coxa sweep
#   Waist rotation          →  Body roll via alternating femur angles
#   Foot stomp              →  Rapid femur drop + body bounce
#   Hip sway                →  Alternating femur angles + coxa flow
#   Crossed arms            →  Front leg coxae crossed inward
#   Body lean               →  All coxae tilted in one direction
#
# LEARNING NOTE — Why adapt human dances to a hexapod?
#   A hexapod has 6 legs, not 2 arms + 2 legs. But the front two legs
#   can act as "arms" (gesturing, waving) while the middle and rear
#   legs provide stability. The coxa joint provides horizontal rotation
#   (like a shoulder/hip), the femur provides vertical lift (like raising
#   an arm/leg), and the tibia provides extension (like a knee/elbow).
#   By mapping human dance movements to these joint groups, we can
#   create recognizable dance moves on a very different body plan.


def azonto_shoulder(beats: int = 1) -> DanceMove:
    """Azonto shoulder isolation via coxa oscillation on front legs.

    LEARNING NOTE — Azonto:
        Azonto is a Ghanaian dance style characterized by sharp, isolated
        shoulder movements. On the hexapod, we simulate this by rapidly
        oscillating the front leg coxae (horizontal rotation) while keeping
        the other legs stable. The SNAP transition creates the sharp,
        percussive quality of azonto.

        Style tags: afrobeat, azonto, ghana, percussive
    """
    angles = _standing()
    # Front-left "shoulder" pop: coxa rotates outward sharply
    angles = _with_leg(angles, 0, coxa=70, femur=85, tibia=85)
    # Front-right "shoulder" pop: coxa rotates outward sharply
    angles = _with_leg(angles, 5, coxa=110, femur=85, tibia=85)
    return DanceMove(
        name="azonto_shoulder",
        angles=angles,
        beats=beats,
        transition=TransitionType.SNAP,
        feet_on_ground=4,
        style_tags=["african", "azonto", "ghana", "afrobeat", "percussive", "shoulder"],
    )


def gwara_gwara(beats: int = 2) -> DanceMove:
    """Gwara gwara: leg kick + arm swing combo.

    LEARNING NOTE — Gwara Gwara:
        Gwara gwara is a South African dance move popularized by DJ Bongz.
        It features a kicking leg motion combined with an arm swing. On the
        hexapod:
        - One front leg kicks out (femur lift + tibia extension)
        - The other front leg swings (coxa sweep)
        - Middle/rear legs provide stability
        - The AFRO_SHUFFLE transition creates the quick alternating pattern

        Style tags: african, gwara_gwara, south_africa, gqom, amapiano
    """
    angles = _standing()
    # Front-left "kick": femur up, tibia extended
    angles = _with_leg(angles, 0, coxa=90, femur=60, tibia=50)
    # Front-right "arm swing": coxa swept outward
    angles = _with_leg(angles, 5, coxa=120, femur=80, tibia=80)
    # Slight body lean for style
    for leg in [1, 2]:  # Left mid/rear: slight lean
        angles[leg * 3 + 1] = 85
    return DanceMove(
        name="gwara_gwara",
        angles=angles,
        beats=beats,
        transition=TransitionType.AFRO_SHUFFLE,
        feet_on_ground=4,
        style_tags=["african", "gwara_gwara", "south_africa", "gqom", "amapiano", "kick"],
    )


def shaku_shaku(beats: int = 2) -> DanceMove:
    """Shaku shaku: crossed arms + leg cross pattern.

    LEARNING NOTE — Shaku Shaku:
        Shaku shaku is a Nigerian street dance characterized by crossed
        arms and crossed legs. On the hexapod:
        - Front legs cross inward (like crossed arms)
        - Mid legs cross slightly for the "leg cross" effect
        - The SNAP transition creates the sharp, staccato quality
        - Often danced to Afrobeat music at ~110-120 BPM

        Style tags: african, shaku_shaku, nigeria, afrobeat, street
    """
    angles = _standing()
    # Crossed "arms": front legs inward
    angles = _with_leg(angles, 0, coxa=110, femur=85, tibia=85)
    angles = _with_leg(angles, 5, coxa=70, femur=85, tibia=85)
    # Crossed "legs": mid legs slightly crossed
    angles = _with_leg(angles, 1, coxa=95, femur=90, tibia=90)
    angles = _with_leg(angles, 4, coxa=85, femur=90, tibia=90)
    return DanceMove(
        name="shaku_shaku",
        angles=angles,
        beats=beats,
        transition=TransitionType.SNAP,
        feet_on_ground=4,
        style_tags=["african", "shaku_shaku", "nigeria", "afrobeat", "street", "cross"],
    )


def alkayida(beats: int = 2) -> DanceMove:
    """Alkayida: waist rotation via body roll + arm wave.

    LEARNING NOTE — Alkayida:
        Alkayida is a Ghanaian dance style (the name means "Qaeda" in
        a playful, reclaimed sense). It features fluid waist rotations
        and arm waves. On the hexapod:
        - Alternating femur angles create a "body roll" effect
        - Front leg coxae sweep for the arm wave
        - The WAVE transition creates the fluid, continuous motion
        - Danced to Azonto/Afrobeat music

        Style tags: african, alkayida, ghana, azonto, afrobeat, fluid
    """
    angles = _standing()
    # Body roll: left side up, right side down
    for leg in [0, 1, 2]:
        angles[leg * 3 + 1] = 80  # Left femurs up
    for leg in [3, 4, 5]:
        angles[leg * 3 + 1] = 100  # Right femurs down
    # Arm wave: front legs sweep outward
    angles = _with_leg(angles, 0, coxa=65, femur=75, tibia=65)
    angles = _with_leg(angles, 5, coxa=115, femur=75, tibia=65)
    return DanceMove(
        name="alkayida",
        angles=angles,
        beats=beats,
        transition=TransitionType.WAVE,
        feet_on_ground=4,
        style_tags=["african", "alkayida", "ghana", "azonto", "afrobeat", "fluid", "waist"],
    )


def zanku(beats: int = 2) -> DanceMove:
    """Zanku: leg lift + body lean combo.

    LEARNING NOTE — Zanku:
        Zanku (also "Zanku Legwork") is a Nigerian dance style popularized
        by Zlatan. It features a distinctive leg lift with a body lean.
        On the hexapod:
        - One front leg lifts high (femur=55, tibia=45)
        - Body leans to the opposite side for balance
        - The AFRO_SHUFFLE transition creates the quick alternating pattern
        - Danced to Afrobeat at ~115-125 BPM

        Style tags: african, zanku, nigeria, afrobeat, legwork
    """
    angles = _standing()
    # Front-left leg high lift
    angles = _with_leg(angles, 0, coxa=90, femur=55, tibia=45)
    # Body lean right for balance
    for leg in [3, 4, 5]:
        angles[leg * 3 + 1] = 95  # Right femurs down slightly
    # Front-right "arm" out for style
    angles = _with_leg(angles, 5, coxa=105, femur=85, tibia=85)
    return DanceMove(
        name="zanku",
        angles=angles,
        beats=beats,
        transition=TransitionType.AFRO_SHUFFLE,
        feet_on_ground=4,
        style_tags=["african", "zanku", "nigeria", "afrobeat", "legwork", "lean"],
    )


def amapiano_stomp(beats: int = 1) -> DanceMove:
    """Amapiano foot stomp via rapid femur drop + body bounce.

    LEARNING NOTE — Amapiano:
        Amapiano is a South African house music subgenre characterized
        by deep bass, log drums, and a distinctive "stomp" dance move.
        On the hexapod:
        - Rapid femur drop on one side simulates the stomp
        - Body bounce (all femurs) adds the characteristic amapiano groove
        - The BOUNCE transition creates the springy, rebounding feel
        - Danced at ~112-115 BPM

        Style tags: african, amapiano, south_africa, house, stomp, bounce
    """
    angles = _standing()
    # Stomp: right side femurs drop sharply
    for leg in [3, 4, 5]:
        angles[leg * 3 + 1] = 105  # Right femurs down (stomp)
    # Left side lifts slightly (preparatory)
    for leg in [0, 1, 2]:
        angles[leg * 3 + 1] = 82  # Left femurs up
    # Body bounce: all tibias compress
    for leg in range(6):
        angles[leg * 3 + 2] = 100  # Tibias down (compress)
    return DanceMove(
        name="amapiano_stomp",
        angles=angles,
        beats=beats,
        transition=TransitionType.BOUNCE,
        feet_on_ground=6,
        height_change=-10,
        style_tags=["african", "amapiano", "south_africa", "house", "stomp", "bounce"],
    )


def soukous_sway(beats: int = 2) -> DanceMove:
    """Soukous hip sway via alternating femur angles + arm flow.

    LEARNING NOTE — Soukous:
        Soukous is a Congolese dance music genre characterized by fluid
        hip movements and flowing arm gestures. On the hexapod:
        - Alternating femur angles create a "hip sway" effect
        - Front leg coxae sweep for flowing arm gestures
        - The SMOOTH transition creates the continuous, liquid quality
        - Danced at ~120-130 BPM

        Style tags: african, soukous, congo, fluid, sway, hip
    """
    angles = _standing()
    # Hip sway: alternating left/right femur heights
    for leg in [0, 1, 2]:
        angles[leg * 3 + 1] = 82  # Left femurs up (hip up)
    for leg in [3, 4, 5]:
        angles[leg * 3 + 1] = 98  # Right femurs down (hip down)
    # Arm flow: front legs sweep gracefully
    angles = _with_leg(angles, 0, coxa=75, femur=80, tibia=75)
    angles = _with_leg(angles, 5, coxa=105, femur=80, tibia=75)
    return DanceMove(
        name="soukous_sway",
        angles=angles,
        beats=beats,
        transition=TransitionType.SMOOTH,
        feet_on_ground=4,
        style_tags=["african", "soukous", "congo", "fluid", "sway", "hip"],
    )


# ─── Move Library Catalog ──────────────────────────────────────────────────

# ALL_MOVES maps move name → factory function.
# Each factory takes (beats: int = 1) and returns a DanceMove.
# This is the primary API for looking up moves by name.

ALL_MOVES: dict[str, Callable[..., DanceMove]] = {
    # ── Body moves ──
    "sway_right": body_sway_right,
    "sway_left": body_sway_left,
    "bounce_up": body_bounce_up,
    "bounce_down": body_bounce_down,
    "lean_forward": body_lean_forward,
    "lean_back": body_lean_back,
    "wiggle": body_wiggle,

    # ── Leg moves ──
    "lift_FL": leg_lift_front_left,
    "lift_FR": leg_lift_front_right,
    "lift_ML": leg_lift_mid_left,
    "lift_MR": leg_lift_mid_right,
    "lift_RL": leg_lift_rear_left,
    "lift_RR": leg_lift_rear_right,
    "wave_FL": leg_wave_front_left,
    "wave_FR": leg_wave_front_right,
    "tap_FL": leg_tap_front_left,
    "tap_FR": leg_tap_front_right,

    # ── Arm moves ──
    "arms_up": arms_up,
    "arm_out_left": arms_out_left,
    "arm_out_right": arms_out_right,
    "arms_crossed": arms_crossed,

    # ── Poses ──
    "standing": pose_standing,
    "tall": pose_tall,
    "crouch": pose_crouch,
    "twist_left": pose_twist_left,
    "twist_right": pose_twist_right,

    # ── Combos ──
    "spin_right": spin_right,
    "spin_left": spin_left,
    "bob_weave": bob_and_weave,

    # ── African primitives ──
    "azonto_shoulder": azonto_shoulder,
    "gwara_gwara": gwara_gwara,
    "shaku_shaku": shaku_shaku,
    "alkayida": alkayida,
    "zanku": zanku,
    "amapiano_stomp": amapiano_stomp,
    "soukous_sway": soukous_sway,
}

# MOVE_CATEGORIES groups moves by their category for browsing.
MOVE_CATEGORIES: dict[str, list[str]] = {
    "BODY": ["sway_right", "sway_left", "bounce_up", "bounce_down",
             "lean_forward", "lean_back", "wiggle"],
    "LEGS": ["lift_FL", "lift_FR", "lift_ML", "lift_MR", "lift_RL", "lift_RR",
             "wave_FL", "wave_FR", "tap_FL", "tap_FR"],
    "ARMS": ["arms_up", "arm_out_left", "arm_out_right", "arms_crossed"],
    "POSES": ["standing", "tall", "crouch", "twist_left", "twist_right"],
    "COMBOS": ["spin_right", "spin_left", "bob_weave"],
    "AFRICAN": ["azonto_shoulder", "gwara_gwara", "shaku_shaku", "alkayida",
                "zanku", "amapiano_stomp", "soukous_sway"],
}


# ─── Public API ────────────────────────────────────────────────────────────


def get_move(name: str, beats: int = 1) -> DanceMove:
    """Get a pre-built dance move by name.

    Args:
        name: Move name from ALL_MOVES (e.g., "sway_right", "azonto_shoulder").
        beats: Number of beats to hold the move (default 1).

    Returns:
        A DanceMove object.

    Raises:
        KeyError: If the move name is not found.

    Example:
        >>> move = get_move("azonto_shoulder", beats=2)
        >>> move.name
        'azonto_shoulder'
        >>> len(move.angles)
        18
    """
    if name not in ALL_MOVES:
        available = sorted(ALL_MOVES.keys())
        raise KeyError(
            f"Unknown move: '{name}'. Available moves: {available}"
        )
    return ALL_MOVES[name](beats=beats)


def list_moves() -> list[str]:
    """List all available move names, sorted alphabetically.

    Returns:
        Sorted list of move name strings.
    """
    return sorted(ALL_MOVES.keys())


def list_moves_by_category(category: str) -> list[str]:
    """List moves in a specific category.

    Args:
        category: One of "BODY", "LEGS", "ARMS", "POSES", "COMBOS", "AFRICAN".

    Returns:
        List of move names in that category, or empty list if category not found.
    """
    return MOVE_CATEGORIES.get(category.upper(), [])


def list_moves_by_genre(genre: str) -> list[str]:
    """List moves tagged with a specific genre/style.

    This searches the style_tags of each move for a match. Useful for
    building genre-appropriate routines automatically.

    Args:
        genre: Genre or style tag to search for (e.g., "afrobeat", "soukous",
            "percussive", "fluid").

    Returns:
        List of move names matching the genre tag.
    """
    genre_lower = genre.lower()
    matches = []
    for name, factory in ALL_MOVES.items():
        move = factory(beats=1)
        if any(genre_lower in tag.lower() for tag in move.style_tags):
            matches.append(name)
    return sorted(matches)


def create_routine(
    name: str,
    move_names: list[str],
    bpm: float = 120.0,
    description: str = "",
    creator: str = "dance-robot",
    origin_genre: str = "unknown",
    difficulty: int = 1,
    beats_per_move: int | list[int] | None = None,
) -> DanceRoutine:
    """Create a DanceRoutine from a list of move names.

    This is the primary API for building dance routines. Instead of
    constructing DanceMove objects manually, you provide a list of
    move names and optional beat counts.

    Args:
        name: Name for the routine.
        move_names: List of move names (from ALL_MOVES).
        bpm: Recommended BPM for the routine.
        description: Human-readable description.
        creator: Who created this routine.
        origin_genre: The genre this routine originates from.
        difficulty: 1-5 difficulty rating.
        beats_per_move: Optional beat count(s). Can be:
            - None: each move uses its default beat count (1)
            - int: all moves use this beat count
            - list[int]: each move uses the corresponding beat count

    Returns:
        A DanceRoutine ready for execution.

    Example:
        >>> routine = create_routine(
        ...     "Azonto Groove",
        ...     ["standing", "azonto_shoulder", "sway_right", "azonto_shoulder", "standing"],
        ...     bpm=120,
        ...     origin_genre="afrobeat",
        ...     beats_per_move=[2, 1, 1, 1, 2],
        ... )
    """
    moves: list[DanceMove] = []

    # Resolve beats_per_move
    if beats_per_move is None:
        beat_counts = [1] * len(move_names)
    elif isinstance(beats_per_move, int):
        beat_counts = [beats_per_move] * len(move_names)
    else:
        beat_counts = list(beats_per_move)
        if len(beat_counts) != len(move_names):
            raise ValueError(
                f"beats_per_move length ({len(beat_counts)}) must match "
                f"move_names length ({len(move_names)})"
            )

    for move_name, beats in zip(move_names, beat_counts):
        moves.append(get_move(move_name, beats=beats))

    return DanceRoutine(
        name=name,
        moves=moves,
        bpm=bpm,
        description=description,
        creator=creator,
        origin_genre=origin_genre,
        difficulty=difficulty,
    )


# ─── Convenience / smoke test ──────────────────────────────────────────────


def _smoke_test() -> None:
    """Quick validation: create every move and check angles.

    Run with:  python -m dance_robot.dance.move_library
    """
    from loguru import logger

    logger.info(f"Move library smoke test: {len(ALL_MOVES)} moves")

    for name in sorted(ALL_MOVES.keys()):
        try:
            move = get_move(name, beats=1)
            assert len(move.angles) == 18, f"{name}: expected 18 angles, got {len(move.angles)}"
            assert move.beats >= 1, f"{name}: beats must be >= 1"
            assert 0 <= move.feet_on_ground <= 6, f"{name}: feet_on_ground out of range"
            # Check all angles are in [0, 180]
            for i, a in enumerate(move.angles):
                assert 0.0 <= a <= 180.0, f"{name}: angle[{i}]={a} out of range"
        except Exception as e:
            logger.error(f"Move '{name}' failed validation: {e}")
            raise

    logger.info(f"✅ All {len(ALL_MOVES)} moves validated successfully")

    # Test create_routine
    routine = create_routine(
        "Test Routine",
        ["standing", "sway_right", "sway_left", "standing"],
        bpm=120,
        beats_per_move=[2, 1, 1, 2],
    )
    assert routine.total_beats == 6
    assert routine.move_count == 4
    logger.info(f"✅ create_routine works: {routine.name} ({routine.total_beats} beats)")

    # Test genre filtering
    afrobeat_moves = list_moves_by_genre("afrobeat")
    logger.info(f"Afrobeat-tagged moves: {afrobeat_moves}")

    logger.info("✅ Move library smoke test complete")


if __name__ == "__main__":
    _smoke_test()
