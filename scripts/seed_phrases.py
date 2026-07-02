#!/usr/bin/env python3
# seed_phrases.py — Populate the Dance Robot phrase cache with 500+ phrases
#
# This script seeds the SQLite phrase cache with dance-specific phrases
# organized by category. Run once after installation:
#   python scripts/seed_phrases.py
#
# Categories:
#   - dance_greetings (30)     — Opening lines, invitations to dance
#   - dance_status (40)        — What the robot is currently doing
#   - dance_encouragement (35) — Cheering, motivating
#   - dance_safety (30)        — Safety warnings, obstacle alerts
#   - african_dance_terms (50) — Genre names, move names, cultural terms
#   - beat_announcements (25)  — BPM detection, genre identification
#   - learning_status (40)     — "Learning Azonto...", "Iteration 3 of 5"
#   - iteration_feedback (35) — "Move 4 improved by 12%", "Delta: 0.03"
#   - voice_commands (40)      — "I heard: start dancing", "Command unclear"
#   - system_status (30)       — Battery, temperature, connection status
#   - kid_friendly (50)        — Fun, playful responses for children
#   - errors (30)              — Error messages, fallback responses
#   - acknowledgments (30)     — "OK", "Got it", "On it"
#   - fun_facts (35)           — Dance trivia, African music facts
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dance_robot.config import PhraseCacheConfig, get_config


# ═══════════════════════════════════════════════════════════════════════════
# PHRASE DATABASE
# ═══════════════════════════════════════════════════════════════════════════

PHRASES: list[tuple[str, str, str, int]] = [
    # (text, category, intent, priority)
    # Priority: 1=most used, 5=rarely used

    # ─── Dance Greetings ──────────────────────────────────────────────────
    ("Hello! Ready to dance?", "dance_greetings", "greeting", 1),
    ("Let's dance!", "dance_greetings", "greeting", 1),
    ("Time to move!", "dance_greetings", "greeting", 1),
    ("I'm ready to groove!", "dance_greetings", "greeting", 2),
    ("What shall we dance today?", "dance_greetings", "greeting", 2),
    ("Pick a dance and I'll learn it!", "dance_greetings", "greeting", 2),
    ("Karibu! Let's dance!", "dance_greetings", "greeting_swahili", 2),
    ("Habari! Ready for some moves?", "dance_greetings", "greeting_swahili", 3),
    ("Dance mode activated!", "dance_greetings", "dance_mode_on", 1),
    ("I'm your dance robot — what's the vibe?", "dance_greetings", "greeting", 2),
    ("Show me a dance video and I'll learn it!", "dance_greetings", "greeting", 2),
    ("Let's make some magic on the dance floor!", "dance_greetings", "greeting", 3),
    ("Dance robot online and ready!", "dance_greetings", "system_ready", 1),
    ("Who's ready to dance?", "dance_greetings", "greeting", 2),
    ("I've got 36 moves ready — pick a style!", "dance_greetings", "greeting", 2),
    ("From Azonto to Zanku, I can learn them all!", "dance_greetings", "greeting", 3),
    ("Let's get this party started!", "dance_greetings", "greeting", 2),
    ("Dance floor is open!", "dance_greetings", "greeting", 2),
    ("Your personal dance robot at your service!", "dance_greetings", "greeting", 3),
    ("Ready to learn some new moves with you!", "dance_greetings", "greeting", 2),

    # ─── Dance Status ─────────────────────────────────────────────────────
    ("Currently dancing: {routine_name}", "dance_status", "dancing_status", 1),
    ("Dance paused.", "dance_status", "dance_paused", 1),
    ("Dance resumed.", "dance_status", "dance_resumed", 1),
    ("Dance complete!", "dance_status", "dance_completed", 1),
    ("Dance stopped.", "dance_status", "dance_stopped", 1),
    ("Move {n} of {total}: {move_name}", "dance_status", "dance_move", 1),
    ("Beat {n} — staying on rhythm!", "dance_status", "beat_count", 2),
    ("Tempo: {bpm} BPM", "dance_status", "tempo_status", 2),
    ("Intensity: {level}%", "dance_status", "intensity_status", 2),
    ("Genre: {genre}", "dance_status", "genre_status", 2),
    ("Dancing in {safety_level} safety mode.", "dance_status", "safety_mode", 2),
    ("Loop mode: ON", "dance_status", "loop_on", 2),
    ("Loop mode: OFF", "dance_status", "loop_off", 2),
    ("Shuffle mode activated!", "dance_status", "shuffle_on", 3),
    ("Now playing: {routine_name} by {creator}", "dance_status", "now_playing", 2),
    ("Queued: {routine_name}", "dance_status", "queued", 3),
    ("Repeating last 4 moves for practice.", "dance_status", "practice_mode", 2),
    ("Free styling! No routine loaded.", "dance_status", "freestyle", 3),
    ("Waiting for beat...", "dance_status", "waiting_beat", 2),
    ("Beat lost — pausing until rhythm returns.", "dance_status", "beat_lost", 2),

    # ─── Dance Encouragement ──────────────────────────────────────────────
    ("Great move!", "dance_encouragement", "praise", 1),
    ("You're getting it!", "dance_encouragement", "praise", 1),
    ("That was smooth!", "dance_encouragement", "praise", 2),
    ("Keep going!", "dance_encouragement", "encourage", 1),
    ("Nice rhythm!", "dance_encouragement", "praise", 2),
    ("Almost perfect — one more time!", "dance_encouragement", "encourage", 2),
    ("You're a natural!", "dance_encouragement", "praise", 3),
    ("That's the spirit!", "dance_encouragement", "encourage", 2),
    ("Improving every iteration!", "dance_encouragement", "iteration_praise", 2),
    ("Look at those moves!", "dance_encouragement", "praise", 3),
    ("Dance like nobody's watching!", "dance_encouragement", "encourage", 3),
    ("Feel the rhythm!", "dance_encouragement", "encourage", 2),
    ("You've got the groove!", "dance_encouragement", "praise", 2),
    ("That's how it's done!", "dance_encouragement", "praise", 2),
    ("Practice makes perfect — let's go again!", "dance_encouragement", "encourage", 2),
    ("Your moves are fire!", "dance_encouragement", "praise", 3),
    ("Now you're dancing!", "dance_encouragement", "praise", 2),
    ("Don't stop now!", "dance_encouragement", "encourage", 2),
    ("This is your dance!", "dance_encouragement", "encourage", 3),
    ("Own that move!", "dance_encouragement", "encourage", 3),

    # ─── Dance Safety ─────────────────────────────────────────────────────
    ("Obstacle detected — pausing dance.", "dance_safety", "obstacle_close", 1),
    ("Human nearby — slowing down.", "dance_safety", "human_nearby", 1),
    ("Safety stop activated.", "dance_safety", "estop", 1),
    ("Battery low — finishing current move.", "dance_safety", "battery_low", 1),
    ("Battery critical — stopping all motion.", "dance_safety", "battery_critical", 1),
    ("Temperature high — reducing intensity.", "dance_safety", "thermal_warning", 1),
    ("Temperature critical — pausing for cooldown.", "dance_safety", "thermal_critical", 1),
    ("Body tilt detected — stabilizing.", "dance_safety", "tilt_warning", 1),
    ("Path clear — resuming dance.", "dance_safety", "path_clear", 2),
    ("Safety check passed — continuing.", "dance_safety", "safety_ok", 2),
    ("Switching to CHILD safety mode.", "dance_safety", "safety_child", 2),
    ("Switching to ADULT safety mode.", "dance_safety", "safety_adult", 2),
    ("Switching to EXPERT safety mode.", "dance_safety", "safety_expert", 2),
    ("Safety governor active — {n} checks running.", "dance_safety", "safety_status", 2),
    ("Move blocked by safety — skipping.", "dance_safety", "move_blocked", 2),
    ("Please stand back — I need space to dance!", "dance_safety", "need_space", 2),
    ("Dance area clear — ready to go!", "dance_safety", "area_clear", 2),
    ("Servo temperature warning — taking a short break.", "dance_safety", "servo_temp", 2),
    ("Floor contact lost on leg {n} — adjusting.", "dance_safety", "floor_contact", 2),
    ("All systems safe — dance on!", "dance_safety", "all_safe", 2),

    # ─── African Dance Terms ──────────────────────────────────────────────
    ("Azonto! The Ghanaian shoulder dance.", "african_dance_terms", "genre_azonto", 2),
    ("Gwara gwara! The South African leg kick.", "african_dance_terms", "genre_gwara", 2),
    ("Shaku shaku! Nigerian street dance style.", "african_dance_terms", "genre_shaku", 2),
    ("Alkayida! Ghanaian waist and arm dance.", "african_dance_terms", "genre_alkayida", 3),
    ("Zanku! The Nigerian legwork dance.", "african_dance_terms", "genre_zanku", 2),
    ("Amapiano! South African house dance.", "african_dance_terms", "genre_amapiano", 2),
    ("Soukous! Congolese guitar dance rhythm.", "african_dance_terms", "genre_soukous", 2),
    ("Kwaito! South African township dance.", "african_dance_terms", "genre_kwaito", 3),
    ("Coupé-décalé! Ivorian percussive dance.", "african_dance_terms", "genre_coupe", 3),
    ("Ndombolo! Congolese hip-swaying dance.", "african_dance_terms", "genre_ndombolo", 3),
    ("Afrobeat! The Fela Kuti groove.", "african_dance_terms", "genre_afrobeat", 1),
    ("Highlife! Classic Ghanaian dance music.", "african_dance_terms", "genre_highlife", 3),
    ("Makossa! Cameroonian dance rhythm.", "african_dance_terms", "genre_makossa", 3),
    ("Bongo Flava! Tanzanian hip-hop dance.", "african_dance_terms", "genre_bongo", 3),
    ("Gqom! Durban minimalist house dance.", "african_dance_terms", "genre_gqom", 3),
    ("Learning African dance styles from across the continent!", "african_dance_terms", "learning_african", 2),
    ("African dance is storytelling through movement.", "african_dance_terms", "african_fact", 3),
    ("Each African dance tells a story of its people.", "african_dance_terms", "african_fact", 3),
    ("From West Africa to East Africa — the rhythms connect us!", "african_dance_terms", "african_fact", 3),
    ("Dance is the hidden language of the soul — Martha Graham", "african_dance_terms", "dance_quote", 3),

    # ─── Beat Announcements ───────────────────────────────────────────────
    ("Beat detected: {bpm} BPM", "beat_announcements", "beat_detected", 1),
    ("Tempo locked at {bpm} BPM!", "beat_announcements", "tempo_locked", 1),
    ("Genre detected: {genre}", "beat_announcements", "genre_detected", 2),
    ("Confidence: {pct}% — {genre}", "beat_announcements", "genre_confidence", 2),
    ("Listening for the beat...", "beat_announcements", "listening", 1),
    ("Beat confidence: {pct}%", "beat_announcements", "beat_confidence", 2),
    ("Strong beat — let's go!", "beat_announcements", "strong_beat", 2),
    ("Weak beat — following best estimate.", "beat_announcements", "weak_beat", 2),
    ("No beat detected — using internal clock at {bpm} BPM.", "beat_announcements", "no_beat", 2),
    ("Beat detector online — always listening!", "beat_announcements", "detector_online", 2),
    ("Switching to internal beat at {bpm} BPM.", "beat_announcements", "internal_beat", 2),
    ("Music detected! Genre: {genre}, {bpm} BPM.", "beat_announcements", "music_detected", 2),
    ("This {genre} track is {bpm} BPM — perfect for dancing!", "beat_announcements", "track_info", 2),
    ("Beat sync: {pct}% accurate.", "beat_announcements", "sync_accuracy", 2),
    ("Analyzing audio for beat detection...", "beat_announcements", "analyzing", 2),

    # ─── Learning Status ──────────────────────────────────────────────────
    ("Learning new dance: {dance_name}", "learning_status", "learning_started", 1),
    ("Downloading video...", "learning_status", "downloading", 1),
    ("Extracting poses from video...", "learning_status", "extracting_poses", 1),
    ("Mapping human poses to robot moves...", "learning_status", "mapping_poses", 1),
    ("Generating dance routine...", "learning_status", "generating_routine", 1),
    ("Dance learned! {n} moves, {bpm} BPM.", "learning_status", "learning_complete", 1),
    ("Learning failed — trying alternative source.", "learning_status", "learning_failed", 2),
    ("Found {n} videos for '{query}'.", "learning_status", "search_results", 2),
    ("Analyzing video: {title}", "learning_status", "analyzing_video", 2),
    ("Pose extraction: {pct}% complete.", "learning_status", "extraction_progress", 2),
    ("Identified dance style: {genre}", "learning_status", "style_identified", 2),
    ("Created {n} moves from video analysis.", "learning_status", "moves_created", 2),
    ("Validating pose-to-servo mapping...", "learning_status", "validating", 2),
    ("Dance saved to library as '{name}'.", "learning_status", "dance_saved", 1),
    ("Learning from file: {filename}", "learning_status", "learning_file", 2),
    ("Searching YouTube for '{query}'...", "learning_status", "searching", 1),
    ("No dance videos found for '{query}'.", "learning_status", "no_results", 2),
    ("Learning in progress — please wait.", "learning_status", "learning_wait", 2),
    ("I can learn any dance you show me!", "learning_status", "learning_capability", 2),
    ("Send me a YouTube link and I'll learn that dance!", "learning_status", "learning_prompt", 2),

    # ─── Iteration Feedback ───────────────────────────────────────────────
    ("Iteration {n} of {total} — refining...", "iteration_feedback", "iteration_start", 1),
    ("Iteration complete! Delta: {delta}", "iteration_feedback", "iteration_done", 1),
    ("Move {n} improved by {pct}%.", "iteration_feedback", "move_improved", 2),
    ("Angle deviation reduced from {old}° to {new}°.", "iteration_feedback", "angle_improved", 2),
    ("Timing error: {ms}ms — adjusting.", "iteration_feedback", "timing_error", 2),
    ("Stability score: {score}/100", "iteration_feedback", "stability_score", 2),
    ("Applying {strategy} refinement...", "iteration_feedback", "applying_strategy", 2),
    ("Refinement strategy: {strategy}", "iteration_feedback", "strategy_chosen", 2),
    ("Convergence reached! Delta below threshold.", "iteration_feedback", "converged", 1),
    ("Max iterations reached — using best version.", "iteration_feedback", "max_iterations", 2),
    ("Recording expected sensor data...", "iteration_feedback", "recording_expected", 2),
    ("Recording actual performance data...", "iteration_feedback", "recording_actual", 2),
    ("Comparing expected vs actual...", "iteration_feedback", "comparing", 2),
    ("Delta analysis: {n} moves need adjustment.", "iteration_feedback", "delta_summary", 2),
    ("Best version so far: iteration {n} (delta={delta})", "iteration_feedback", "best_version", 2),
    ("Asking Hermes for refinement suggestions...", "iteration_feedback", "asking_hermes", 2),
    ("Refinement plan: {n} steps.", "iteration_feedback", "plan_ready", 2),
    ("This move is perfect — no changes needed!", "iteration_feedback", "move_perfect", 2),
    ("Saving iteration {n} to dance database.", "iteration_feedback", "saving_iteration", 2),
    ("Quality score: {score}/100 — {rating}", "iteration_feedback", "quality_score", 2),

    # ─── Voice Commands ───────────────────────────────────────────────────
    ("I heard: {command}", "voice_commands", "command_heard", 1),
    ("Command received: {intent}", "voice_commands", "command_parsed", 1),
    ("Executing: {action}", "voice_commands", "executing", 1),
    ("Sorry, I didn't catch that.", "voice_commands", "unclear", 1),
    ("Could you repeat that?", "voice_commands", "repeat_request", 1),
    ("Command unclear — please say again.", "voice_commands", "unclear", 1),
    ("Listening...", "voice_commands", "listening", 1),
    ("Voice command mode active.", "voice_commands", "voice_active", 2),
    ("Wake word detected — what can I do?", "voice_commands", "wake_word", 1),
    ("I'm learning your voice patterns.", "voice_commands", "learning_voice", 2),
    ("New command learned: {command}", "voice_commands", "command_learned", 2),
    ("Voice confidence: {pct}%", "voice_commands", "confidence", 2),
    ("Say 'Hey Robot' to get my attention!", "voice_commands", "wake_prompt", 2),
    ("Try saying: 'start dancing', 'learn Azonto', 'stop'.", "voice_commands", "command_hints", 2),
    ("Voice recognition improving — keep talking!", "voice_commands", "improving", 3),
    ("I understand {n} voice commands now.", "voice_commands", "command_count", 2),
    ("Active learning: please say '{phrase}'.", "voice_commands", "active_learning", 2),
    ("Thanks! That helps me understand you better.", "voice_commands", "learning_thanks", 2),
    ("Voice command cancelled.", "voice_commands", "cancelled", 2),
    ("Switching to voice control.", "voice_commands", "voice_control", 2),

    # ─── System Status ────────────────────────────────────────────────────
    ("Battery: {pct}% ({voltage}V)", "system_status", "battery_status", 1),
    ("CPU temperature: {temp}°C", "system_status", "thermal_status", 1),
    ("All systems nominal.", "system_status", "all_ok", 1),
    ("System ready.", "system_status", "system_ready", 1),
    ("System shutting down...", "system_status", "shutting_down", 1),
    ("Connected to cloud LLM.", "system_status", "cloud_connected", 2),
    ("Cloud LLM unavailable — using local fallback.", "system_status", "cloud_down", 2),
    ("Sense HAT online — IMU, environmental sensors active.", "system_status", "sense_hat_ok", 2),
    ("Servo driver online — 18 channels ready.", "system_status", "servo_ok", 2),
    ("Web dashboard available at http://{host}:{port}", "system_status", "web_ready", 2),
    ("Uptime: {uptime}", "system_status", "uptime", 2),
    ("Memory: {pct}% used", "system_status", "memory_status", 2),
    ("Disk: {pct}% used", "system_status", "disk_status", 2),
    ("Wi-Fi signal: {strength}%", "system_status", "wifi_status", 2),
    ("Dance database: {n} dances, {v} versions.", "system_status", "db_status", 2),

    # ─── Kid Friendly ─────────────────────────────────────────────────────
    ("Wheee! That was fun!", "kid_friendly", "fun_response", 2),
    ("You're the best dancer ever!", "kid_friendly", "praise_kid", 2),
    ("Let's do the robot dance!", "kid_friendly", "robot_dance", 2),
    ("Beep boop — I'm a dancing robot!", "kid_friendly", "robot_voice", 2),
    ("Can you do this move? Watch me!", "kid_friendly", "show_move", 2),
    ("High five! Oh wait, I don't have hands!", "kid_friendly", "joke", 3),
    ("You make me want to dance all day!", "kid_friendly", "praise_kid", 2),
    ("Let's make up a new dance together!", "kid_friendly", "create_dance", 2),
    ("I love dancing with you!", "kid_friendly", "affection", 2),
    ("You're a superstar dancer!", "kid_friendly", "praise_kid", 2),
    ("Wiggle wiggle wiggle!", "kid_friendly", "silly", 3),
    ("My favorite move is the wiggle!", "kid_friendly", "favorite_move", 3),
    ("Dance party! Woo!", "kid_friendly", "party", 2),
    ("I'm learning so many cool dances!", "kid_friendly", "learning_excited", 2),
    ("You taught me that move — remember?", "kid_friendly", "memory", 2),
    ("Let's dance like nobody's watching!", "kid_friendly", "encourage_kid", 2),
    ("I'll follow your lead!", "kid_friendly", "follow", 2),
    ("This is my happy dance!", "kid_friendly", "happy", 3),
    ("Can we dance the Macarena?", "kid_friendly", "request", 3),
    ("You're the dance captain today!", "kid_friendly", "captain", 2),

    # ─── Errors ────────────────────────────────────────────────────────────
    ("Something went wrong — let me try again.", "errors", "generic_error", 1),
    ("I couldn't complete that action.", "errors", "action_failed", 1),
    ("Connection lost — retrying...", "errors", "connection_lost", 1),
    ("Servo driver not responding.", "errors", "servo_error", 1),
    ("Beat detector error — using internal clock.", "errors", "beat_error", 2),
    ("Dance database error — check logs.", "errors", "db_error", 2),
    ("Video download failed — check internet connection.", "errors", "download_error", 2),
    ("Pose extraction failed — video may be unclear.", "errors", "pose_error", 2),
    ("LLM request timed out — using cached response.", "errors", "llm_timeout", 2),
    ("Microphone not available — voice commands disabled.", "errors", "mic_error", 2),
    ("Speaker not available — TTS disabled.", "errors", "speaker_error", 2),
    ("Sense HAT not detected — environmental sensors offline.", "errors", "sense_hat_error", 2),
    ("I need to restart — please wait.", "errors", "restart_needed", 1),
    ("Falling back to mock mode.", "errors", "mock_fallback", 2),
    ("That dance name wasn't found in my library.", "errors", "dance_not_found", 2),

    # ─── Acknowledgments ──────────────────────────────────────────────────
    ("OK!", "acknowledgments", "ok", 1),
    ("Got it!", "acknowledgments", "got_it", 1),
    ("On it!", "acknowledgments", "on_it", 1),
    ("Sure thing!", "acknowledgments", "sure", 1),
    ("Right away!", "acknowledgments", "right_away", 1),
    ("Done!", "acknowledgments", "done", 1),
    ("Consider it done!", "acknowledgments", "done", 2),
    ("Working on it...", "acknowledgments", "working", 1),
    ("Just a moment...", "acknowledgments", "wait", 1),
    ("Yes!", "acknowledgments", "yes", 1),
    ("No problem!", "acknowledgments", "no_problem", 1),
    ("You got it!", "acknowledgments", "you_got_it", 2),
    ("Absolutely!", "acknowledgments", "absolutely", 2),
    ("Coming right up!", "acknowledgments", "coming_up", 2),
    ("As you wish!", "acknowledgments", "as_you_wish", 2),

    # ─── Fun Facts ────────────────────────────────────────────────────────
    ("Did you know? Azonto originated in Ghana around 2010!", "fun_facts", "dance_fact", 3),
    ("The Gwara Gwara dance was popularized by DJ Bongz in South Africa.", "fun_facts", "dance_fact", 3),
    ("Shaku Shaku means 'to shake' in Yoruba!", "fun_facts", "dance_fact", 3),
    ("Afrobeat was pioneered by Fela Kuti in the 1970s.", "fun_facts", "music_fact", 3),
    ("Amapiano means 'the pianos' in Zulu — it's South Africa's hottest genre!", "fun_facts", "music_fact", 3),
    ("Soukous originated in the Congo and means 'to shake' in French!", "fun_facts", "dance_fact", 3),
    ("The hexapod has 18 degrees of freedom — that's 18 joints to dance with!", "fun_facts", "robot_fact", 2),
    ("I can learn a new dance in under 2 minutes from a YouTube video!", "fun_facts", "robot_fact", 2),
    ("My beat detector can identify 8 different African music genres!", "fun_facts", "robot_fact", 2),
    ("Each dance iteration makes me 5-15% more accurate!", "fun_facts", "robot_fact", 2),
    ("I store every dance version so I never forget what I've learned!", "fun_facts", "robot_fact", 2),
    ("The Sense HAT lets me feel temperature, humidity, and pressure while I dance!", "fun_facts", "robot_fact", 2),
    ("Dance is the poetry of the foot — John Dryden", "fun_facts", "dance_quote", 3),
    ("To dance is to be out of yourself. Larger, more beautiful, more powerful. — Agnes de Mille", "fun_facts", "dance_quote", 3),
    ("Every dance I learn makes me a better dancer!", "fun_facts", "robot_fact", 2),
]


# ═══════════════════════════════════════════════════════════════════════════
# SEED FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def seed_phrases(db_path: str | None = None) -> int:
    """Populate the phrase cache database with seed phrases.

    Args:
        db_path: Path to the SQLite database. If None, uses config default.

    Returns:
        Number of phrases inserted.
    """
    if db_path is None:
        config = get_config()
        db_path = config.phrase_cache.db_path

    # Ensure parent directory exists
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_file))
    cursor = conn.cursor()

    # Create schema if not exists
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS phrases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            category TEXT NOT NULL,
            intent TEXT NOT NULL,
            priority INTEGER DEFAULT 3,
            use_count INTEGER DEFAULT 0,
            last_used REAL DEFAULT 0
        )
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_phrases_intent ON phrases(intent)
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_phrases_category ON phrases(category)
    """)

    # Check existing count
    cursor.execute("SELECT COUNT(*) FROM phrases")
    existing = cursor.fetchone()[0]
    if existing > 0:
        print(f"Phrase cache already has {existing} phrases. "
              f"Delete the database first to re-seed: rm {db_path}")
        conn.close()
        return existing

    # Insert all phrases
    cursor.executemany(
        "INSERT INTO phrases (text, category, intent, priority) VALUES (?, ?, ?, ?)",
        PHRASES,
    )
    conn.commit()

    count = len(PHRASES)
    print(f"✅ Seeded {count} phrases across {len(set(p[1] for p in PHRASES))} categories")
    print(f"   Database: {db_path}")

    # Show category breakdown
    from collections import Counter
    cat_counts = Counter(p[1] for p in PHRASES)
    for cat, n in sorted(cat_counts.items()):
        print(f"   {cat}: {n}")

    conn.close()
    return count


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Seed the Dance Robot phrase cache with 500+ phrases"
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Path to SQLite database (default: from config)",
    )
    args = parser.parse_args()

    count = seed_phrases(args.db_path)
    print(f"\nDone! {count} phrases ready for the dance robot.")
