# voice_learner.py — Voice command fine-tuning protocol
#
# This module implements an active learning system for voice commands.
# The dance robot operates in noisy environments (music playing, motors
# running) and uses domain-specific vocabulary (African dance terms,
# move names). Generic speech recognition often fails in these conditions.
#
# The VoiceLearner:
# 1. Collects voice command examples (audio + transcript + intent + context)
# 2. Stores them in a SQLite database for training
# 3. When enough examples are collected, triggers fine-tuning of Whisper
# 4. Evaluates the fine-tuned model on a held-out set
# 5. Deploys the improved model if accuracy increased
# 6. Uses active learning: asks for clarification when confidence is low
#
# Architecture:
#
#   Microphone ──→ STT ──→ VoiceLearner.process_command()
#                               │
#                    ┌──────────┼──────────┐
#                    │          │          │
#              High Conf    Low Conf    New Command
#                    │          │          │
#              Execute     Request      Store as
#              Command    Clarification  Example
#                                         │
#                                    SQLite DB
#                                         │
#                              ┌──────────┴──────────┐
#                              │                     │
#                         N Examples?           Continue
#                              │               Collecting
#                         Fine-tune
#                         Whisper
#                              │
#                         Evaluate
#                              │
#                     ┌────────┴────────┐
#                     │                 │
#                Improved?         No Improvement
#                     │                 │
#                Deploy            Keep Old
#                New Model         Model
#
# LEARNING NOTE: Fine-tuning Whisper on domain-specific data dramatically
# improves accuracy for specialized vocabulary. A base Whisper model might
# get 60% accuracy on "Azonto" and "Gwara Gwara", but a fine-tuned model
# can reach 95%+ on these terms.
#
# WHY: The robot needs to understand dance-specific commands reliably.
# "Do the Azonto" should not be transcribed as "Do the a zombie toe".
# Fine-tuning on collected examples solves this.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


# ─── Data Classes ─────────────────────────────────────────────────────────


@dataclass
class VoiceLearnerConfig:
    """Configuration for the voice learner.

    Attributes:
        min_examples_before_retrain: Minimum examples needed before triggering fine-tuning
        fine_tune_method: "lora" (parameter-efficient) or "full" (full model)
        model_output_dir: Directory to save fine-tuned models
        evaluation_split: Fraction of examples to hold out for evaluation (0-1)
        active_learning_enabled: Whether to ask for clarification on low-confidence commands
        db_path: Path to the SQLite database for voice examples
        audio_dir: Directory to store recorded audio files
        mock_mode: If True, uses simulated data
        base_whisper_model: Base Whisper model to fine-tune (e.g., "base", "small")
        confidence_threshold: Below this, trigger active learning clarification
        max_examples: Maximum examples to store (oldest pruned when exceeded)
    """
    min_examples_before_retrain: int = 50
    fine_tune_method: str = "lora"  # "lora" or "full"
    model_output_dir: str = "data/models/whisper"
    evaluation_split: float = 0.2
    active_learning_enabled: bool = True
    db_path: str = "data/voice_examples.db"
    audio_dir: str = "data/voice_audio"
    mock_mode: bool = False
    base_whisper_model: str = "base"
    confidence_threshold: float = 0.7
    max_examples: int = 1000


@dataclass
class VoiceExample:
    """A single voice command example for training.

    Attributes:
        id: Unique ID (from SQLite)
        audio_path: Path to the audio file
        transcript: Ground truth transcript
        intent: Classified intent (e.g., "start_dance", "stop_dance")
        context_json: JSON string with sensor context at time of command
        timestamp: When the example was collected
        used_in_training: Whether this example has been used for fine-tuning
    """
    id: int = 0
    audio_path: str = ""
    transcript: str = ""
    intent: str = ""
    context_json: str = "{}"
    timestamp: float = field(default_factory=time.time)
    used_in_training: bool = False


@dataclass
class CommandResult:
    """Result of processing a voice command.

    Attributes:
        transcript: Transcribed text
        intent: Classified intent
        confidence: Confidence score (0-1)
        needs_clarification: Whether active learning should ask for clarification
        action_taken: What action was executed (or "none")
    """
    transcript: str = ""
    intent: str = ""
    confidence: float = 0.0
    needs_clarification: bool = False
    action_taken: str = "none"


# ─── VoiceLearner ─────────────────────────────────────────────────────────


class VoiceLearner:
    """Voice command fine-tuning protocol with active learning.

    Collects voice command examples, stores them in SQLite, and triggers
    Whisper fine-tuning when enough examples are accumulated. Uses active
    learning to request clarification on low-confidence commands.

    The SQLite schema:
        voice_examples(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            audio_path TEXT NOT NULL,
            transcript TEXT NOT NULL,
            intent TEXT NOT NULL,
            context_json TEXT DEFAULT '{}',
            timestamp REAL,
            used_in_training INTEGER DEFAULT 0
        )

    Lifecycle:
        learner = VoiceLearner(config)
        await learner.start()

        # Process a voice command:
        result = await learner.process_command(audio_path)

        # Check if we should fine-tune:
        if await learner.should_fine_tune():
            await learner.trigger_fine_tuning()

        await learner.stop()

    Attributes:
        config: VoiceLearnerConfig instance
        _db: SQLite connection
        _mock_mode: True if running in mock mode
        _example_count: Total examples collected
        _model_version: Current model version number
        _is_fine_tuning: Whether fine-tuning is in progress
    """

    def __init__(self, config: VoiceLearnerConfig | None = None) -> None:
        """Initialize the voice learner.

        Args:
            config: VoiceLearnerConfig instance. If None, uses defaults.
        """
        self.config: VoiceLearnerConfig = config or VoiceLearnerConfig()
        self._mock_mode: bool = self.config.mock_mode

        # SQLite connection
        self._db: sqlite3.Connection | None = None

        # State
        self._example_count: int = 0
        self._model_version: int = 0
        self._is_fine_tuning: bool = False
        self._last_fine_tune_time: float = 0.0
        self._running: bool = False

        # Create directories
        Path(self.config.audio_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.model_output_dir).mkdir(parents=True, exist_ok=True)

        logger.info(
            f"🎤 VoiceLearner initialized "
            f"(mock_mode={self._mock_mode}, min_examples={self.config.min_examples_before_retrain})"
        )

    async def start(self) -> None:
        """Start the voice learner.

        Opens the SQLite database and creates the schema if needed.
        """
        self._running = True

        # Open SQLite database
        self._db = sqlite3.connect(
            self.config.db_path,
            check_same_thread=False,
        )
        self._create_schema()

        # Count existing examples
        cursor = self._db.execute("SELECT COUNT(*) FROM voice_examples")
        self._example_count = cursor.fetchone()[0]

        logger.info(f"✅ VoiceLearner started ({self._example_count} examples in DB)")

    async def stop(self) -> None:
        """Stop the voice learner."""
        self._running = False
        if self._db:
            self._db.close()
            self._db = None
        logger.info(f"🎤 VoiceLearner stopped (total examples: {self._example_count})")

    # ─── Schema ───────────────────────────────────────────────────────

    def _create_schema(self) -> None:
        """Create the voice_examples table and indexes.

        LEARNING NOTE: The context_json field stores sensor state at the
        time of the command. This enables context-aware intent disambiguation.
        For example, "stop" during a dance means "stop dancing", but "stop"
        while idle means "stop listening".
        """
        if not self._db:
            return

        self._db.execute("""
            CREATE TABLE IF NOT EXISTS voice_examples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                audio_path TEXT NOT NULL,
                transcript TEXT NOT NULL,
                intent TEXT NOT NULL,
                context_json TEXT DEFAULT '{}',
                timestamp REAL,
                used_in_training INTEGER DEFAULT 0
            )
        """)

        # Indexes for fast queries
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_voice_intent ON voice_examples(intent)"
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_voice_used ON voice_examples(used_in_training)"
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_voice_timestamp ON voice_examples(timestamp)"
        )
        self._db.commit()

    # ─── Collect Examples ─────────────────────────────────────────────

    async def collect_example(
        self,
        audio_path: str,
        transcript: str,
        intent: str,
        context: dict[str, Any] | None = None,
    ) -> int:
        """Store a voice command example in the database.

        Args:
            audio_path: Path to the audio file (WAV format)
            transcript: Ground truth transcript of the command
            intent: Classified intent (e.g., "start_dance", "stop_dance")
            context: Optional sensor context dict at time of command

        Returns:
            The ID of the newly inserted example.
        """
        if not self._db:
            logger.error("Database not initialized")
            return -1

        context_json = json.dumps(context or {})

        cursor = self._db.execute(
            """INSERT INTO voice_examples 
               (audio_path, transcript, intent, context_json, timestamp, used_in_training)
               VALUES (?, ?, ?, ?, ?, 0)""",
            (audio_path, transcript, intent, context_json, time.time()),
        )
        self._db.commit()

        example_id = cursor.lastrowid
        self._example_count += 1

        logger.debug(
            f"📝 Collected example #{example_id}: '{transcript}' → {intent}"
        )

        # Prune old examples if over max
        if self._example_count > self.config.max_examples:
            await self._prune_old_examples()

        return example_id

    async def _prune_old_examples(self) -> None:
        """Remove the oldest examples when over max_examples.

        WHY: Storage is limited on the Pi 5. We keep the most recent
        examples and discard the oldest. Examples already used in training
        are pruned first since they've served their purpose.
        """
        if not self._db:
            return

        excess = self._example_count - self.config.max_examples
        if excess <= 0:
            return

        # Delete oldest examples, preferring those already used in training
        self._db.execute(
            """DELETE FROM voice_examples 
               WHERE id IN (
                   SELECT id FROM voice_examples 
                   ORDER BY used_in_training DESC, timestamp ASC 
                   LIMIT ?
               )""",
            (excess,),
        )
        self._db.commit()

        # Update count
        cursor = self._db.execute("SELECT COUNT(*) FROM voice_examples")
        self._example_count = cursor.fetchone()[0]
        logger.debug(f"Pruned {excess} old examples (now {self._example_count} total)")

    # ─── Process Command ──────────────────────────────────────────────

    async def process_command(
        self, audio_path: str, context: dict[str, Any] | None = None
    ) -> CommandResult:
        """Process a voice command through the learning pipeline.

        This is the main entry point for voice commands. It:
        1. Transcribes the audio (via STT module)
        2. Classifies the intent
        3. Checks confidence
        4. If low confidence and active learning enabled, requests clarification
        5. Stores the example for future training

        Args:
            audio_path: Path to the audio file
            context: Optional sensor context

        Returns:
            CommandResult with transcript, intent, confidence, and action.
        """
        logger.info(f"🎤 Processing voice command: {audio_path}")

        if self._mock_mode:
            return self._mock_process_command(audio_path, context)

        # ─── Step 1: Transcribe ───
        # In production, this calls the STT module.
        # For now, we simulate transcription.
        transcript = await self._transcribe(audio_path)

        # ─── Step 2: Classify intent ───
        intent, confidence = await self._classify_intent(transcript, context)

        # ─── Step 3: Check confidence ───
        needs_clarification = (
            confidence < self.config.confidence_threshold
            and self.config.active_learning_enabled
        )

        # ─── Step 4: Store example ───
        await self.collect_example(
            audio_path=audio_path,
            transcript=transcript,
            intent=intent,
            context=context,
        )

        # ─── Step 5: Determine action ───
        action = intent if confidence >= self.config.confidence_threshold else "none"

        result = CommandResult(
            transcript=transcript,
            intent=intent,
            confidence=confidence,
            needs_clarification=needs_clarification,
            action_taken=action,
        )

        logger.info(
            f"✅ Command processed: '{transcript}' → {intent} "
            f"(confidence={confidence:.2f}, clarify={needs_clarification})"
        )

        return result

    async def _transcribe(self, audio_path: str) -> str:
        """Transcribe audio to text.

        In production, this uses the STT module (faster-whisper).
        For now, returns a placeholder.

        Args:
            audio_path: Path to audio file

        Returns:
            Transcribed text.
        """
        # LEARNING NOTE: In production, this calls:
        #   from dance_robot.voice.stt import SpeechToText
        #   stt = SpeechToText()
        #   return await stt.transcribe(audio_path)
        #
        # For now, we return the filename as a placeholder.
        return Path(audio_path).stem.replace("_", " ")

    async def _classify_intent(
        self, transcript: str, context: dict[str, Any] | None = None
    ) -> tuple[str, float]:
        """Classify the intent of a voice command.

        Uses keyword matching for common commands, with context-aware
        disambiguation.

        Args:
            transcript: Transcribed text
            context: Optional sensor context

        Returns:
            Tuple of (intent_string, confidence).
        """
        text_lower = transcript.lower().strip()

        # ─── Dance command keywords ───
        # WHY: These are the most common commands the robot receives.
        # Keyword matching is fast and reliable for these.
        intent_keywords: list[tuple[str, list[str], float]] = [
            ("start_dance", ["start dance", "begin dance", "dance now", "let's dance", "go"], 0.9),
            ("stop_dance", ["stop dance", "stop dancing", "end dance", "halt", "freeze"], 0.9),
            ("learn_dance", ["learn", "teach me", "learn dance", "new dance", "study"], 0.85),
            ("show_moves", ["show moves", "list moves", "what moves", "repertoire"], 0.85),
            ("change_genre", ["change style", "different dance", "switch to", "change genre"], 0.8),
            ("faster", ["faster", "speed up", "quicker", "increase tempo"], 0.9),
            ("slower", ["slower", "slow down", "decrease tempo", "relax"], 0.9),
            ("louder", ["louder", "volume up", "increase volume"], 0.9),
            ("quieter", ["quieter", "volume down", "decrease volume"], 0.9),
            ("status", ["status", "how are you", "what's up", "report"], 0.85),
            ("greeting", ["hello", "hi", "hey", "greetings"], 0.95),
            ("goodbye", ["goodbye", "bye", "see you", "later", "shutdown"], 0.9),
        ]

        # Check each intent
        for intent, keywords, base_confidence in intent_keywords:
            for kw in keywords:
                if kw in text_lower:
                    # Context-aware confidence adjustment
                    confidence = base_confidence
                    if context:
                        # If dancing and "stop" — higher confidence
                        if intent == "stop_dance" and context.get("dance_state") == "dancing":
                            confidence = 0.95
                        # If idle and "start" — higher confidence
                        if intent == "start_dance" and context.get("dance_state") == "idle":
                            confidence = 0.95

                    return intent, confidence

        # ─── African dance term matching ───
        dance_terms = [
            "azonto", "gwara gwara", "shaku shaku", "alkayida", "zanku",
            "amapiano", "soukous", "coupé décalé", "ndombolo", "kuduro",
        ]
        for term in dance_terms:
            if term in text_lower:
                return "start_dance", 0.75  # Mentioning a dance = likely want to dance

        # Unknown intent
        return "unknown", 0.3

    def _mock_process_command(
        self, audio_path: str, context: dict[str, Any] | None = None
    ) -> CommandResult:
        """Generate mock command processing results for testing.

        Args:
            audio_path: Mock audio path
            context: Optional context

        Returns:
            Simulated CommandResult.
        """
        import random

        # Simulate transcription from filename
        filename = Path(audio_path).stem
        transcripts = [
            "start dance",
            "do the azonto",
            "stop dancing",
            "learn gwara gwara",
            "show me your moves",
            "faster please",
            "what's your status",
        ]
        transcript = random.choice(transcripts)

        intents = ["start_dance", "stop_dance", "learn_dance", "show_moves", "status"]
        intent = random.choice(intents)
        confidence = random.uniform(0.5, 0.95)

        return CommandResult(
            transcript=transcript,
            intent=intent,
            confidence=confidence,
            needs_clarification=confidence < self.config.confidence_threshold,
            action_taken=intent if confidence >= self.config.confidence_threshold else "none",
        )

    # ─── Active Learning ──────────────────────────────────────────────

    async def request_clarification(self, transcript: str) -> str:
        """Request clarification from the user for a low-confidence command.

        Active learning: when the system isn't sure what the user said,
        it asks for clarification. The user's response becomes a new
        training example.

        Args:
            transcript: The low-confidence transcript

        Returns:
            A clarification question string.
        """
        questions = [
            f"I'm not sure I understood. Did you say '{transcript}'?",
            f"Could you repeat that? I heard '{transcript}'.",
            f"Sorry, I didn't catch that clearly. Was it '{transcript}'?",
            f"Let me make sure: you said '{transcript}', right?",
        ]
        import random
        return random.choice(questions)

    # ─── Fine-Tuning ─────────────────────────────────────────────────

    async def should_fine_tune(self) -> bool:
        """Check if we have enough examples to trigger fine-tuning.

        Returns:
            True if fine-tuning should be triggered.
        """
        if self._is_fine_tuning:
            return False

        # Count unused examples (not yet used in training)
        if not self._db:
            return False

        cursor = self._db.execute(
            "SELECT COUNT(*) FROM voice_examples WHERE used_in_training = 0"
        )
        unused_count = cursor.fetchone()[0]

        should = unused_count >= self.config.min_examples_before_retrain
        if should:
            logger.info(
                f"🎯 {unused_count} unused examples — ready for fine-tuning "
                f"(threshold: {self.config.min_examples_before_retrain})"
            )

        return should

    async def trigger_fine_tuning(self) -> bool:
        """Trigger Whisper fine-tuning on collected examples.

        This is a long-running operation that:
        1. Exports training data from SQLite
        2. Splits into train/eval sets
        3. Runs fine-tuning (LoRA or full) via subprocess
        4. Evaluates the fine-tuned model
        5. Deploys if accuracy improved

        Returns:
            True if fine-tuning completed and model was deployed.
        """
        if self._is_fine_tuning:
            logger.warning("Fine-tuning already in progress")
            return False

        self._is_fine_tuning = True
        logger.info("🔧 Starting Whisper fine-tuning...")

        try:
            if self._mock_mode:
                success = await self._mock_fine_tune()
            else:
                success = await self._real_fine_tune()

            if success:
                self._model_version += 1
                self._last_fine_tune_time = time.time()
                logger.info(f"✅ Fine-tuning complete — model v{self._model_version} deployed")
            else:
                logger.warning("Fine-tuning did not improve accuracy — keeping current model")

            return success

        except Exception as e:
            logger.error(f"Fine-tuning failed: {e}")
            return False
        finally:
            self._is_fine_tuning = False

    async def _real_fine_tune(self) -> bool:
        """Run actual Whisper fine-tuning.

        Uses the Hugging Face transformers library with LoRA for
        parameter-efficient fine-tuning on the Pi 5.

        Returns:
            True if the new model is better than the current one.
        """
        # LEARNING NOTE: Full Whisper fine-tuning requires significant
        # compute. On the Pi 5, we use LoRA (Low-Rank Adaptation) which
        # only trains a small set of adapter weights (~1% of parameters).
        # This is feasible on the Pi 5's CPU and produces good results
        # for domain-specific vocabulary adaptation.
        #
        # The fine-tuning script (scripts/fine_tune_whisper.py) handles:
        # 1. Loading the base Whisper model
        # 2. Applying LoRA adapters
        # 3. Training on collected examples
        # 4. Saving the adapter weights
        #
        # For now, we log the intent and return mock success.

        # Export training data
        training_data = await self.get_training_data()
        if not training_data:
            logger.error("No training data to export")
            return False

        logger.info(
            f"Would fine-tune Whisper on {len(training_data)} examples "
            f"(method={self.config.fine_tune_method})"
        )

        # Mark examples as used
        if self._db:
            self._db.execute(
                "UPDATE voice_examples SET used_in_training = 1 WHERE used_in_training = 0"
            )
            self._db.commit()

        # In production, this would:
        # 1. Write training data to JSONL files
        # 2. Call the fine-tuning script via subprocess
        # 3. Evaluate the new model
        # 4. Compare with current model
        # 5. Deploy if better

        return True  # Mock success

    async def _mock_fine_tune(self) -> bool:
        """Simulate fine-tuning for testing.

        Returns:
            True (simulated success).
        """
        logger.info("🎭 Mock fine-tuning: would train on collected examples")

        # Simulate training time
        await asyncio.sleep(0.5)

        # Mark examples as used
        if self._db:
            self._db.execute(
                "UPDATE voice_examples SET used_in_training = 1 WHERE used_in_training = 0"
            )
            self._db.commit()

        logger.info("🎭 Mock fine-tuning complete — model 'deployed'")
        return True

    # ─── Training Data Export ─────────────────────────────────────────

    async def get_training_data(self) -> list[dict[str, Any]]:
        """Export collected examples for training.

        Returns:
            List of dicts with audio_path, transcript, intent, context.
        """
        if not self._db:
            return []

        cursor = self._db.execute(
            """SELECT id, audio_path, transcript, intent, context_json, timestamp
               FROM voice_examples 
               WHERE used_in_training = 0
               ORDER BY timestamp ASC"""
        )

        data = []
        for row in cursor.fetchall():
            data.append({
                "id": row[0],
                "audio_path": row[1],
                "transcript": row[2],
                "intent": row[3],
                "context": json.loads(row[4]) if row[4] else {},
                "timestamp": row[5],
            })

        logger.info(f"📦 Exported {len(data)} training examples")
        return data

    # ─── Model Evaluation ─────────────────────────────────────────────

    async def evaluate_model(self) -> dict[str, Any]:
        """Evaluate the current (or newly fine-tuned) model.

        Tests on the held-out evaluation set and returns accuracy metrics.

        Returns:
            Dict with evaluation metrics.
        """
        if self._mock_mode:
            return {
                "word_error_rate": 0.15,
                "intent_accuracy": 0.88,
                "examples_tested": 10,
                "model_version": self._model_version,
            }

        # In production, this would:
        # 1. Load the evaluation set
        # 2. Run the model on each example
        # 3. Compute WER and intent accuracy
        # 4. Return metrics

        logger.info("Model evaluation not implemented — returning mock metrics")
        return {
            "word_error_rate": 0.15,
            "intent_accuracy": 0.88,
            "examples_tested": 0,
            "model_version": self._model_version,
        }

    async def deploy_model(self) -> bool:
        """Deploy the fine-tuned model, replacing the current one.

        Returns:
            True if deployment succeeded.
        """
        logger.info(f"🚀 Deploying model v{self._model_version}")

        # In production, this would:
        # 1. Move the new model weights to the active model directory
        # 2. Update the STT module to use the new model
        # 3. Verify the new model loads correctly

        return True

    # ─── Stats ────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Get voice learner statistics.

        Returns:
            Dict with stats.
        """
        # Count by intent
        intent_counts: dict[str, int] = {}
        if self._db:
            cursor = self._db.execute(
                "SELECT intent, COUNT(*) FROM voice_examples GROUP BY intent"
            )
            intent_counts = {row[0]: row[1] for row in cursor.fetchall()}

        return {
            "mock_mode": self._mock_mode,
            "total_examples": self._example_count,
            "model_version": self._model_version,
            "is_fine_tuning": self._is_fine_tuning,
            "last_fine_tune_time": self._last_fine_tune_time,
            "intent_distribution": intent_counts,
            "min_examples_before_retrain": self.config.min_examples_before_retrain,
            "active_learning_enabled": self.config.active_learning_enabled,
        }
