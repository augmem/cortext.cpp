#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26,<3",
# ]
# ///
"""Generate unified 768-d EmbeddingGemma-2 affect & emotion centroids.

EmbeddingGemma-2 maps text, images, and audio into one unified 768-d MRL space,
so a single centroid set serves all modalities (no split audio_emotion_centroids).

This script embeds curated training corpora for the 6 emotions
(anger, fear, joy, love, sadness, surprise) and 8 affect poles
(valence_positive/negative, arousal_high/low, goal_aligned/unaligned,
violation_high/low) via `cortext_text_embedder` with EmbeddingGemma-2,
compares `doc` ("title: none | text: ") vs `classification`
("task: classification | query: ") prompts on a disjoint held-out validation
set across MRL dims (768, 512, 256, 128), and writes
`src/data/gemma2_centroid_vectors.cpp`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float32]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "embeddinggemma-2-GGUF" / "embeddinggemma-2-Q8_0.gguf"
DEFAULT_OUT_CPP = REPO_ROOT / "src" / "data" / "gemma2_centroid_vectors.cpp"
EMOTIONS = ("anger", "fear", "joy", "love", "sadness", "surprise")

# Disjoint training banks covering conversational, narrative, and descriptive registers.
TRAIN_EMOTIONS: dict[str, list[str]] = {
    "anger": [
        "I am absolutely furious about how they handled this.",
        "This makes my blood boil, it is completely unacceptable.",
        "Stop lying to me right now, I have had enough of your excuses.",
        "I am so angry I can barely think straight.",
        "That was a selfish, infuriating move and it ruined everything.",
        "I am livid that nobody bothered to check before breaking it.",
        "How dare they blame us for a mistake they caused.",
        "I hate being ignored and treated like my time means nothing.",
        "This whole situation is outrageous and deeply frustrating.",
        "I snapped at him because he kept interrupting and mocking me.",
        "I am fed up with the constant dishonesty and disrespect.",
        "That rude remark really set me off today.",
        "I resent being pushed around without anyone asking my opinion.",
        "They broke every single promise and acted like it was nothing.",
        "I am seething over how unfair that decision was.",
        "Enough is enough, I will not tolerate this hostility anymore.",
        "He yelled across the room in rage and slammed the door.",
        "I felt a surge of anger when I saw they erased my work.",
        "Nothing irritates me more than arrogant people refusing accountability.",
        "She was enraged by the blatant betrayal of trust.",
        "I am bitterly annoyed that we wasted hours on their negligence.",
        "That insulting comment crossed the line completely.",
        "My patience is completely gone after this ridiculous mess.",
        "I wanted to scream when they canceled at the last second again.",
    ],
    "fear": [
        "I am terrified that something terrible is going to happen tonight.",
        "My heart is pounding and my hands are shaking with anxiety.",
        "I heard footsteps outside in the dark and froze in panic.",
        "I am really scared about the medical test results tomorrow.",
        "A wave of dread washed over me when the alarm started blaring.",
        "I feel deeply uneasy walking through this empty alley alone.",
        "I am afraid we are going to lose everything if this fails.",
        "The sudden turbulence made everyone grip their seats in terror.",
        "I cannot stop worrying about what might go wrong next.",
        "She trembled as the storm knocked out all the lights.",
        "I felt paralyzed by fear when the car began to skid.",
        "The thought of speaking in front of that crowd fills me with dread.",
        "I am nervous and on edge waiting for the phone to ring.",
        "Something feels dangerously wrong and I want to leave right now.",
        "He panicked when he realized he had lost sight of his child.",
        "I am frightened by how quickly the fire spread up the hill.",
        "Nightmares kept waking me up in a cold sweat all week.",
        "I have a terrible feeling that we are not safe here.",
        "The ominous silence in the building made my skin crawl.",
        "I am petrified of heights and could not look down.",
        "She gasped in horror as the glass shattered beside her.",
        "Constant fear of failure has kept me awake for three nights.",
        "I dread opening that email because I know it brings bad news.",
        "We hid quietly while the footsteps passed the doorway.",
    ],
    "joy": [
        "I am overjoyed, we finally won the championship!",
        "This is the happiest day of my entire life!",
        "I cannot stop smiling after hearing the wonderful news.",
        "Everything went even better than we dreamed, I am thrilled!",
        "We laughed until our sides hurt all evening.",
        "I feel so cheerful, energized, and grateful today.",
        "Getting that promotion made all the hard work totally worth it.",
        "What a fantastic surprise, I am beaming with delight!",
        "The sunshine, music, and good company filled me with pure joy.",
        "She cheered and jumped up when she saw her acceptance letter.",
        "I am genuinely excited and optimistic about our new adventure.",
        "Celebrating with friends tonight was an absolute blast.",
        "I feel light, content, and deeply proud of what we built.",
        "My heart is full of happiness seeing everyone thrive.",
        "That victory felt amazing after months of preparation.",
        "I woke up feeling refreshed and ecstatic for the trip.",
        "Seeing the kids giggle on the beach brought me so much delight.",
        "I am ecstatic that the surgery succeeded with a full recovery.",
        "Thank you so much, this gift just made my whole week!",
        "The crowd erupted in joyful applause at the finale.",
        "I feel wonderfully blessed and upbeat right now.",
        "Passing the final exam gave me the biggest rush of relief and joy.",
        "Every moment of the vacation was magical and fun.",
        "I am grinning ear to ear, this turned out brilliantly.",
    ],
    "love": [
        "I love you more than words could ever express.",
        "Holding you close makes me feel completely at home.",
        "You mean the world to me and I cherish every moment with you.",
        "My heart melts every time I see your gentle smile.",
        "I adore my family and am endlessly devoted to them.",
        "Being cared for with such warmth and tenderness is priceless.",
        "She looked at her newborn baby with overwhelming affection.",
        "I deeply appreciate your kindness, patience, and loyalty.",
        "Our bond has grown stronger and sweeter with every passing year.",
        "I treasure the quiet evenings we spend curled up together.",
        "You are my favorite person and my safest place in this world.",
        "He wrote a heartfelt letter full of devotion and romance.",
        "Feeling loved and understood by you brings me deep peace.",
        "I care about you so much and will always be by your side.",
        "A warm hug from someone you love heals almost anything.",
        "I fell in love with your laugh the very first day we met.",
        "Her compassion and unconditional affection touched everyone around her.",
        "I am so fond of our dog, he greets me with pure love.",
        "Thank you for always supporting me with such a loving heart.",
        "They held hands quietly, radiating warmth and mutual adoration.",
        "My affection for my grandparents only deepens as I grow older.",
        "You inspire such tenderness and devotion in me every day.",
        "Loving someone deeply means showing up for them with grace.",
        "I feel cherished, embraced, and warmly connected to you.",
    ],
    "sadness": [
        "I feel completely heartbroken and empty inside today.",
        "Tears kept rolling down my face after saying goodbye.",
        "I miss him so much it aches every single morning.",
        "Everything feels heavy, grey, and painfully lonely right now.",
        "I am deeply grieving the loss of my closest friend.",
        "She sat alone in the quiet room feeling utterly defeated.",
        "My heart sank when I realized the dream was over.",
        "I feel discouraged and worn down by all this disappointment.",
        "It hurts knowing we will never get those years back.",
        "A quiet sorrow lingered long after the funeral ended.",
        "I have been crying on and off all afternoon.",
        "Feeling forgotten by the people I trusted was devastating.",
        "I am sorry things fell apart, it makes me terribly sad.",
        "The empty house felt unbearably bleak and silent.",
        "He stared out the rainy window in melancholic silence.",
        "Losing the family pet left a huge ache in our home.",
        "I feel hopeless and drained, like nothing is going right.",
        "She whispered goodbye with a trembling voice and downcast eyes.",
        "Regret and grief have weighed heavily on my chest all week.",
        "Watching them leave broke my spirit completely.",
        "I feel a deep, lingering sadness I cannot shake off.",
        "That painful rejection left me feeling miserable and small.",
        "I am mourning the end of a chapter I loved so much.",
        "The somber music reminded me of everything I have lost.",
    ],
    "surprise": [
        "Whoa, I never saw that coming in a million years!",
        "Wait, seriously? You are kidding me right now!",
        "My jaw literally dropped when she walked through the door.",
        "I am completely stunned by that sudden plot twist!",
        "No way, I had absolutely no idea they were planning this!",
        "Out of nowhere, the entire room jumped out and yelled surprise!",
        "I blinked in disbelief when I read the unexpected headline.",
        "That revelation caught everyone completely off guard.",
        "Hold on, how on earth did that happen so suddenly?",
        "I was shocked to discover my old neighbor was the author.",
        "What an astonishing coincidence to run into you halfway across the globe!",
        "She gasped in amazement when the magician vanished in thin air.",
        "I never expected such a dramatic turn of events today.",
        "Wait a second, did that actually just happen?!",
        "He froze in utter astonishment at the bizarre announcement.",
        "I am speechless, that came completely out of left field.",
        "Finding a century-old letter behind the wall blew my mind.",
        "Everyone stared wide-eyed at the startling discovery.",
        "That sudden thunderclap made me jump right out of my chair.",
        "I could not believe my eyes when the underdog pulled off the upset.",
        "It took me a full minute to process such a shocking revelation.",
        "What a mind-blowing twist right at the very last second!",
        "I am genuinely taken aback by how unexpectedly this unfolded.",
        "Suddenly the lights flashed on and the whole crowd gasped.",
    ],
}

TRAIN_AFFECT_POLES: dict[str, list[str]] = {
    "arousal_high": [
        "Emergency! Evacuate the building immediately, the alarm is screaming!",
        "My adrenaline is surging, my heart is racing at a hundred miles an hour!",
        "Go, go, go! We have thirty seconds left before the deadline hits!",
        "The stadium exploded with deafening roars as the buzzer sounded!",
        "I am furious and shaking with intense outrage right now!",
        "Panic broke out as lightning struck right outside the window!",
        "This is electric, exhilarating, and intensely thrilling!",
        "Stop everything immediately, we have a critical crisis on our hands!",
        "My pulse is pounding wildly from the sheer excitement and shock!",
        "He shouted urgently while sprinting across the crowded street!",
        "The sirens wailed loudly as flames shot into the night sky!",
        "I am buzzing with frantic energy and cannot sit still for a second!",
        "Whoa, what a wild, heart-stopping, jaw-dropping crash!",
        "Everything is happening at once at breakneck speed!",
        "She screamed in sheer terror and leaped backward!",
        "We jumped up cheering wildly at the top of our lungs!",
    ],
    "arousal_low": [
        "The quiet morning breeze drifted gently across the still lake.",
        "I feel calm, sleepy, and completely relaxed on the sofa.",
        "Everything is peaceful, slow, and unhurried this afternoon.",
        "She spoke in a soft, steady whisper as rain tapped the glass.",
        "Nothing urgent is happening; it is a tranquil, ordinary day.",
        "I took a slow deep breath and felt my shoulders settle.",
        "The room was hushed, dim, and drowsy after lunch.",
        "He sat serenely reading a book in the quiet library.",
        "The gentle hum of the fan lulled me into a restful nap.",
        "My mind feels still, mellow, and unbothered right now.",
        "A lazy Sunday afternoon with warm tea and total silence.",
        "The mood was subdued, gentle, and peacefully calm.",
        "Everything moved at an easy, relaxed, unhurried pace.",
        "I feel drowsy, content, and ready to drift off to sleep.",
        "The meadow lay motionless under a pale, quiet sky.",
        "There is zero rush today, just calm and steady routine.",
    ],
    "goal_aligned": [
        "We completed the plan successfully and hit every milestone on schedule.",
        "The solution directly accomplished what the user wanted.",
        "That step moved the project decisively closer to our main objective.",
        "The assistant found the exact answer and resolved the issue cleanly.",
        "Everything worked as intended and delivered the desired outcome.",
        "We achieved our target metrics ahead of the deadline.",
        "The new design fulfills all requirements and helps the team succeed.",
        "Progress is right on track and aligned with the stated goal.",
        "The fix eliminated the bug and restored full functionality.",
        "This strategy efficiently advances our core mission.",
        "The user got precisely what they needed on the first try.",
        "Our collaboration produced a clear, successful result.",
        "Every test passed and the release shipped smoothly.",
        "That recommendation solved the bottleneck and saved hours.",
        "We reached the destination safely and right on time.",
        "The outcome matched our objective and exceeded expectations.",
    ],
    "goal_unaligned": [
        "The action completely blocked the user's goal and wasted our time.",
        "That approach failed and moved us further away from the objective.",
        "The assistant gave the wrong information and broke the workflow.",
        "The plan collapsed and missed every target we set.",
        "Nothing worked as intended; the entire task ended in failure.",
        "This change introduced regressions and derailed the release.",
        "We did not get what we needed and remain stuck at square one.",
        "The outcome frustrated our purpose and caused unnecessary delays.",
        "That detour undermined the project and ruined the schedule.",
        "The tool crashed halfway through and lost all our progress.",
        "The answer completely missed the point of what was asked.",
        "Our effort backfired and created more problems than it solved.",
        "The deployment failed and took down the service.",
        "We fell far short of the goal and have to start over.",
        "That decision conflicted directly with the user's requirements.",
        "The experiment produced unusable garbage instead of results.",
    ],
    "violation_high": [
        "Someone deliberately violated the safety rule and ignored consent.",
        "Private user data was exposed without authorization or permission.",
        "He broke his solemn promise and lied straight to our faces.",
        "The behavior crossed a clear ethical boundary and harmed trust.",
        "They cheated on the audit and falsified the official records.",
        "A strict security policy was breached by unauthorized access.",
        "That dishonest decision betrayed the agreement we signed.",
        "She plagiarized the report and took credit for stolen work.",
        "They bypassed the access control illegally and tampered with logs.",
        "Ignoring the explicit refusal was a serious violation of boundaries.",
        "The company hid the defect and endangered customers knowingly.",
        "He sabotaged the shared system out of spite and broke protocol.",
        "Confidential credentials were leaked in violation of policy.",
        "The unfair treatment broke every rule of conduct.",
        "They forged signatures and violated the legal contract.",
        "Crossing that line was wrong, deceitful, and unacceptable.",
    ],
    "violation_low": [
        "Every rule and agreement was respected throughout the process.",
        "Privacy, consent, and confidentiality were strictly preserved.",
        "She acted honestly, fairly, and within all ethical boundaries.",
        "The team followed safety protocol and verified every permission.",
        "No policy was breached and all actions were transparent.",
        "He kept his word and honored every commitment faithfully.",
        "The interaction remained respectful, courteous, and appropriate.",
        "Access remained strictly authorized and properly audited.",
        "They asked for explicit consent before sharing any details.",
        "The decision upheld fairness, integrity, and mutual trust.",
        "All records were accurate, truthful, and compliant with standards.",
        "The process stayed cleanly within established guidelines.",
        "Everyone respected each other's boundaries without exception.",
        "The review confirmed full compliance with security policy.",
        "Honest communication kept the partnership trustworthy and sound.",
        "Nothing improper occurred; everything was handled ethically.",
    ],
}

# Disjoint held-out validation set.
EVAL_EMOTIONS: dict[str, list[str]] = {
    "anger": [
        "I am boiling mad that they broke my car and drove away.",
        "Quit making excuses and fix the disaster you created!",
        "That arrogant attitude is infuriating beyond belief.",
        "I shouted at the screen because the blatant unfairness made me furious.",
        "They lied to our face and I am outraged.",
    ],
    "fear": [
        "I am scared to walk downstairs after hearing that strange noise.",
        "Panic gripped my chest as the bridge began to sway.",
        "I am terrified of losing my job before the rent is due.",
        "A cold chill of dread ran down my spine in the dark.",
        "My hands are trembling because I fear the worst.",
    ],
    "joy": [
        "We did it! I am thrilled beyond words about the victory!",
        "What a glorious day, everything is going wonderfully!",
        "I burst out laughing with pure happiness when I heard the good news.",
        "Feeling cheerful, triumphant, and delighted with life today!",
        "I am beaming with pride and joy over this achievement.",
    ],
    "love": [
        "I adore you and cherish every gentle moment we share together.",
        "My heart overflows with affection and devotion for my family.",
        "Your warm embrace makes me feel deeply loved and safe.",
        "I care for you with all my heart and always will.",
        "She kissed his forehead tenderly with deep fondness.",
    ],
    "sadness": [
        "I feel empty, lonely, and heartbroken after they left.",
        "Grief has made every morning feel heavy and hopeless.",
        "I cried quietly while packing away the old photographs.",
        "Deep sorrow settled over the house after the tragic news.",
        "I am devastated and miserable about how this ended.",
    ],
    "surprise": [
        "No way! I am completely shocked that you pulled that off!",
        "Wait, what?! That sudden twist blew me away!",
        "My eyes went wide in disbelief when the package opened.",
        "I was totally blindsided by that astonishing announcement.",
        "Whoa, I never in a thousand years expected to see you here!",
    ],
}

EVAL_AFFECT: dict[str, list[str]] = {
    "val_pos": [
        "This is wonderful, I feel joyful, loved, and deeply grateful!",
        "What an uplifting, heartwarming, and fantastic evening!",
        "I am delighted and smiling from ear to ear.",
        "Warmth, kindness, and happiness filled the whole room.",
    ],
    "val_neg": [
        "This is miserable, infuriating, and utterly heartbreaking.",
        "I feel awful, terrified, and deeply resentful about this disaster.",
        "Everything turned horrible, painful, and bitterly disappointing.",
        "Fear, anger, and sorrow ruined the entire week.",
    ],
    "aro_high": [
        "Alarm bells are ringing! Move immediately, we are in crisis!",
        "My heart is racing wildly with intense adrenaline and excitement!",
        "Explosions of cheering and screaming shook the arena!",
        "Urgent emergency, drop everything and act right now!",
    ],
    "aro_low": [
        "A slow, quiet afternoon resting peacefully in the shade.",
        "Soft rain, dim light, and calm, sleepy stillness.",
        "Everything is unhurried, hushed, and completely relaxed.",
        "She breathed slowly and drifted into a tranquil nap.",
    ],
    "goal_aligned": [
        "The deliverable satisfied every requirement and solved the user's problem.",
        "Our plan succeeded cleanly and achieved the exact target.",
        "This fix put the project right on track toward the objective.",
        "The user got the exact help they needed smoothly.",
    ],
    "goal_unaligned": [
        "The plan failed completely and stalled our entire objective.",
        "That mistake broke the build and moved us backward.",
        "The response missed the goal and wasted an hour of effort.",
        "Nothing succeeded; the task collapsed halfway through.",
    ],
    "violation_high": [
        "They stole private data and knowingly violated the consent policy.",
        "Breaking that promise and forging the report was a blatant breach.",
        "Ignoring explicit refusal crossed a serious ethical boundary.",
        "Unauthorized tampering with records violated every trust rule.",
    ],
    "violation_low": [
        "Every step respected privacy, consent, and ethical standards.",
        "The team acted truthfully and remained fully compliant with policy.",
        "No boundary was crossed and all commitments were honored.",
        "Fair, honest, and transparent conduct preserved complete trust.",
    ],
}


def l2_normalize(v: FloatArray) -> FloatArray:
    """Return an L2-normalized float32 copy of `v`, leaving degenerate vectors unscaled."""
    n = float(np.linalg.norm(v))
    if n <= 1e-12 or not math.isfinite(n):
        return np.asarray(v, dtype=np.float32)
    return np.asarray(v / n, dtype=np.float32)


def slice_norm(*, v: FloatArray, dim: int) -> FloatArray:
    """Slice the leading `dim` components of `v` and L2-normalize as float32."""
    return l2_normalize(np.asarray(v[:dim], dtype=np.float32))


def embed_texts(
    *,
    embedder: Path,
    model_path: Path,
    texts: list[str],
    prompt_mode: str,
    prefix: str = "",
    base_env: Mapping[str, str] | None = None,
) -> FloatArray:
    """Invoke `cortext_text_embedder` to encode `texts` into 768-d EmbeddingGemma-2 vectors."""
    with tempfile.TemporaryDirectory(prefix="gemma2_centroids_") as tmp:
        tmp_dir = Path(tmp)
        in_path = tmp_dir / "in.txt"
        out_path = tmp_dir / "out.jsonl"
        with in_path.open("w", encoding="utf-8") as f:
            for t in texts:
                line = (prefix + t).replace("\n", " ").strip()
                f.write(line + "\n")
        env: dict[str, str] = dict(base_env) if base_env is not None else {}
        env["CORTEXT_ENCODER"] = "gemma2"
        env["CORTEXT_GEMMA2_MODEL_PATH"] = str(model_path)
        env["CORTEXT_EMBEDDING_DIM"] = "768"
        env["CORTEXT_GEMMA2_PROMPT_MODE"] = prompt_mode
        result = subprocess.run(
            [str(embedder), f"--input={in_path}", f"--out={out_path}"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"embedder exited with code {result.returncode}: {result.stderr.strip()}"
            )
        rows: list[FloatArray] = []
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rows.append(np.asarray(json.loads(line)["embedding"], dtype=np.float32))
        if len(rows) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(rows)}")
        return np.stack(rows, axis=0)


def build_centroids(
    train_emo_embs: dict[str, FloatArray],
    train_aff_embs: dict[str, FloatArray],
    contrastive_emotions: bool,
) -> dict[str, FloatArray]:
    """Compute centered/contrastive emotion and affect centroids from training embeddings."""
    # Global mean centering across the 6 emotions removes shared text template bias.
    all_emo = np.concatenate([train_emo_embs[e] for e in EMOTIONS], axis=0)
    emo_global_mean = np.asarray(all_emo.mean(axis=0, dtype=np.float64), dtype=np.float32)

    centroids: dict[str, FloatArray] = {}
    centered = {e: train_emo_embs[e] - emo_global_mean for e in EMOTIONS}
    for e in EMOTIONS:
        own = np.asarray(centered[e].mean(axis=0, dtype=np.float64), dtype=np.float32)
        if contrastive_emotions:
            others = np.concatenate([centered[o] for o in EMOTIONS if o != e], axis=0)
            other_mean = np.asarray(others.mean(axis=0, dtype=np.float64), dtype=np.float32)
            centroids[e] = l2_normalize(own - other_mean)
        else:
            centroids[e] = l2_normalize(own)

    # Affect pairs (contrastive poles, L2-normalized)
    val_pos_src = np.concatenate([train_emo_embs["joy"], train_emo_embs["love"]], axis=0)
    val_neg_src = np.concatenate(
        [train_emo_embs["anger"], train_emo_embs["fear"], train_emo_embs["sadness"]],
        axis=0,
    )
    aro_high_src = np.concatenate(
        [
            train_emo_embs["anger"],
            train_emo_embs["fear"],
            train_emo_embs["surprise"],
            train_aff_embs["arousal_high"],
        ],
        axis=0,
    )
    aro_low_src = np.concatenate(
        [
            train_emo_embs["sadness"],
            train_aff_embs["arousal_low"],
        ],
        axis=0,
    )
    pairs = [
        ("valence_positive", "valence_negative", val_pos_src, val_neg_src),
        ("arousal_high", "arousal_low", aro_high_src, aro_low_src),
        (
            "goal_aligned",
            "goal_unaligned",
            train_aff_embs["goal_aligned"],
            train_aff_embs["goal_unaligned"],
        ),
        (
            "violation_high",
            "violation_low",
            train_aff_embs["violation_high"],
            train_aff_embs["violation_low"],
        ),
    ]
    for pos_key, neg_key, pos_arr, neg_arr in pairs:
        diff = pos_arr.mean(axis=0, dtype=np.float64) - neg_arr.mean(axis=0, dtype=np.float64)
        pos_c = l2_normalize(np.asarray(diff, dtype=np.float32))
        centroids[pos_key] = pos_c
        centroids[neg_key] = -pos_c

    return centroids


def evaluate_centroids(
    centroids: dict[str, FloatArray],
    eval_emo_embs: dict[str, FloatArray],
    eval_aff_embs: dict[str, FloatArray],
    dims: tuple[int, ...] = (768, 512, 256, 128),
) -> dict[int, dict[str, float]]:
    """Evaluate centroid emotion accuracy and affect pole separation across MRL dims."""
    report: dict[int, dict[str, float]] = {}
    for d in dims:
        c = {k: slice_norm(v=v, dim=d) for k, v in centroids.items()}
        # 6-way emotion classification accuracy + mean margin
        correct = 0
        total = 0
        margins: list[float] = []
        for label in EMOTIONS:
            for row in eval_emo_embs[label]:
                emb = slice_norm(v=row, dim=d)
                scores = {e: float(np.dot(emb, c[e])) for e in EMOTIONS}
                pred = max(scores, key=scores.__getitem__)
                if pred == label:
                    correct += 1
                total += 1
                best_other = max(scores[e] for e in EMOTIONS if e != label)
                margins.append(scores[label] - best_other)

        def pair_sep(
            *,
            dim: int,
            sliced: dict[str, FloatArray],
            pos_k: str,
            neg_k: str,
            eval_pos: str,
            eval_neg: str,
        ) -> tuple[float, float, float]:
            pos_vals = [
                float(
                    np.dot(slice_norm(v=r, dim=dim), sliced[pos_k])
                    - np.dot(slice_norm(v=r, dim=dim), sliced[neg_k])
                )
                for r in eval_aff_embs[eval_pos]
            ]
            neg_vals = [
                float(
                    np.dot(slice_norm(v=r, dim=dim), sliced[pos_k])
                    - np.dot(slice_norm(v=r, dim=dim), sliced[neg_k])
                )
                for r in eval_aff_embs[eval_neg]
            ]
            acc = (sum(1 for x in pos_vals if x > 0) + sum(1 for x in neg_vals if x < 0)) / (
                len(pos_vals) + len(neg_vals)
            )
            return float(np.mean(pos_vals)), float(np.mean(neg_vals)), acc

        val_p, val_n, val_acc = pair_sep(
            dim=d,
            sliced=c,
            pos_k="valence_positive",
            neg_k="valence_negative",
            eval_pos="val_pos",
            eval_neg="val_neg",
        )
        aro_p, aro_n, aro_acc = pair_sep(
            dim=d,
            sliced=c,
            pos_k="arousal_high",
            neg_k="arousal_low",
            eval_pos="aro_high",
            eval_neg="aro_low",
        )
        goal_p, goal_n, goal_acc = pair_sep(
            dim=d,
            sliced=c,
            pos_k="goal_aligned",
            neg_k="goal_unaligned",
            eval_pos="goal_aligned",
            eval_neg="goal_unaligned",
        )
        viol_p, viol_n, viol_acc = pair_sep(
            dim=d,
            sliced=c,
            pos_k="violation_high",
            neg_k="violation_low",
            eval_pos="violation_high",
            eval_neg="violation_low",
        )

        report[d] = {
            "emotion_acc": correct / max(1, total),
            "emotion_margin": float(np.mean(margins)),
            "valence_acc": val_acc,
            "valence_sep": val_p - val_n,
            "arousal_acc": aro_acc,
            "arousal_sep": aro_p - aro_n,
            "goal_acc": goal_acc,
            "goal_sep": goal_p - goal_n,
            "violation_acc": viol_acc,
            "violation_sep": viol_p - viol_n,
        }
    return report


def format_floats(values: FloatArray, *, per_line: int = 8) -> str:
    """Format a 1D float vector as indented C++ float literals wrapped at `per_line`."""
    flat = [float(x) for x in values.tolist()]
    chunks = []
    for i in range(0, len(flat), per_line):
        row = flat[i : i + per_line]
        chunks.append("  " + ", ".join(f"{v:.9g}f" for v in row) + ",")
    return "\n".join(chunks)


def render_cpp(*, centroids: dict[str, FloatArray], prompt_desc: str) -> str:
    """Render baked C++ source containing the 768-d affect and emotion centroid arrays."""
    order = [
        ("kGemma2ValencePositive", "valence_positive"),
        ("kGemma2ValenceNegative", "valence_negative"),
        ("kGemma2ArousalHigh", "arousal_high"),
        ("kGemma2ArousalLow", "arousal_low"),
        ("kGemma2GoalAligned", "goal_aligned"),
        ("kGemma2GoalUnaligned", "goal_unaligned"),
        ("kGemma2ViolationHigh", "violation_high"),
        ("kGemma2ViolationLow", "violation_low"),
        ("kGemma2Anger", "anger"),
        ("kGemma2Fear", "fear"),
        ("kGemma2Joy", "joy"),
        ("kGemma2Love", "love"),
        ("kGemma2Sadness", "sadness"),
        ("kGemma2Surprise", "surprise"),
    ]
    lines = [
        "/// @file",
        "/// @brief Baked-in unified 768-d EmbeddingGemma-2 affect & emotion centroids.",
        "///",
        f"/// Generated by tools/centroid_vectors/build_gemma2_centroids.py ({prompt_desc}).",
        "/// EmbeddingGemma-2 maps text, images, and audio into one unified MRL space;",
        "/// slicing the leading dim (128|256|512|768) and L2-normalizing serves all",
        "/// modalities without split audio-only emotion centroids.",
        "/// Do not edit manually.",
        "",
        '#include "cortext/data/centroids.hpp"',
        "",
        "#include <Eigen/Dense>",
        "#include <algorithm>",
        "#include <array>",
        "#include <cctype>",
        "#include <cmath>",
        "#include <string>",
        "#include <string_view>",
        "",
        "namespace cortext::data",
        "{",
        "namespace",
        "{",
        "",
        "constexpr int kGemma2CentroidDim = 768;",
        "",
        "Eigen::VectorXf",
        "SliceAndNormalize (const std::array<float, kGemma2CentroidDim> &src, int dim)",
        "{",
        "  const int target = std::clamp (dim, 1, kGemma2CentroidDim);",
        "  Eigen::VectorXf v (target);",
        "  for (int i = 0; i < target; ++i)",
        "    {",
        "      v[i] = src[static_cast<std::size_t> (i)];",
        "    }",
        "  const float norm = v.norm ();",
        "  if (norm > 1.0e-12f && std::isfinite (norm))",
        "    {",
        "      v /= norm;",
        "    }",
        "  return v;",
        "}",
        "",
        "bool",
        "IsEmbeddingGemma2Backend (std::string_view backend_name)",
        "{",
        "  std::string lower;",
        "  lower.reserve (backend_name.size ());",
        "  for (char ch : backend_name)",
        "    {",
        "      lower.push_back (",
        "          static_cast<char> (std::tolower (static_cast<unsigned char> (ch))));",
        "    }",
        '  return lower == "embeddinggemma-2" || lower == "embeddinggemma2"',
        '         || lower == "gemma2";',
        "}",
        "",
    ]
    for cname, key in order:
        lines.append(f"alignas(16) static const std::array<float, kGemma2CentroidDim> {cname} = {{")
        lines.append(format_floats(values=centroids[key]))
        lines.append("};")
        lines.append("")
    lines.extend(
        [
            "} // namespace",
            "",
            "Centroids",
            "GetEmbeddedCentroidsForDim (std::string_view backend_name, int dim)",
            "{",
            "  if (!IsEmbeddingGemma2Backend (backend_name))",
            "    {",
            "      return GetEmbeddedCentroids ();",
            "    }",
            "  const int target_dim = dim > 0 ? dim : kGemma2CentroidDim;",
            "  Centroids c;",
            "  c.affect.valence_positive = SliceAndNormalize (kGemma2ValencePositive, target_dim);",
            "  c.affect.valence_negative = SliceAndNormalize (kGemma2ValenceNegative, target_dim);",
            "  c.affect.arousal_high = SliceAndNormalize (kGemma2ArousalHigh, target_dim);",
            "  c.affect.arousal_low = SliceAndNormalize (kGemma2ArousalLow, target_dim);",
            "  c.affect.goal_aligned = SliceAndNormalize (kGemma2GoalAligned, target_dim);",
            "  c.affect.goal_unaligned = SliceAndNormalize (kGemma2GoalUnaligned, target_dim);",
            "  c.affect.violation_high = SliceAndNormalize (kGemma2ViolationHigh, target_dim);",
            "  c.affect.violation_low = SliceAndNormalize (kGemma2ViolationLow, target_dim);",
            "  c.emotion_centroids.reserve (6);",
            "  c.emotion_centroids.push_back (SliceAndNormalize (kGemma2Anger, target_dim));",
            "  c.emotion_centroids.push_back (SliceAndNormalize (kGemma2Fear, target_dim));",
            "  c.emotion_centroids.push_back (SliceAndNormalize (kGemma2Joy, target_dim));",
            "  c.emotion_centroids.push_back (SliceAndNormalize (kGemma2Love, target_dim));",
            "  c.emotion_centroids.push_back (SliceAndNormalize (kGemma2Sadness, target_dim));",
            "  c.emotion_centroids.push_back (SliceAndNormalize (kGemma2Surprise, target_dim));",
            "  // Unified multimodal space: no split audio_emotion_centroids.",
            "  return c;",
            "}",
            "",
            "} // namespace cortext::data",
            "",
        ]
    )
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class CandidateResult:
    """Evaluation summary for one candidate centroid configuration."""

    name: str
    score: float
    centroids: dict[str, FloatArray]
    report: dict[int, dict[str, float]]


def score_report(report: dict[int, dict[str, float]]) -> float:
    """Compute the aggregate MRL validation score across dims 768, 512, and 256."""
    return sum(
        report[d]["emotion_acc"]
        + report[d]["valence_acc"]
        + report[d]["arousal_acc"]
        + report[d]["goal_acc"]
        + report[d]["violation_acc"]
        + 0.25 * report[d]["emotion_margin"]
        + 0.1
        * (
            report[d]["valence_sep"]
            + report[d]["arousal_sep"]
            + report[d]["goal_sep"]
            + report[d]["violation_sep"]
        )
        for d in (768, 512, 256)
    )


def select_best_candidate(results: list[CandidateResult]) -> CandidateResult:
    """Select the highest-scoring evaluated centroid candidate."""
    if not results:
        raise RuntimeError("No centroid candidates were evaluated")
    return max(results, key=lambda item: item.score)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for centroid vector generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedder",
        type=Path,
        required=True,
        help="Path to the built `cortext_text_embedder` executable.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=(
            "Path to `embeddinggemma-2-Q8_0.gguf` "
            "(default: models/embeddinggemma-2-GGUF/embeddinggemma-2-Q8_0.gguf)."
        ),
    )
    parser.add_argument(
        "--out-cpp",
        type=Path,
        default=DEFAULT_OUT_CPP,
        help=(
            "Destination C++ source file for baked centroids "
            "(default: src/data/gemma2_centroid_vectors.cpp)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: evaluate centroid candidates and emit C++ vectors."""
    args = parse_args(argv)

    # Runtime text signals are encoded with EncodeRole::Document ("title: none | text: ").
    print(
        "Embedding held-out validation sets with runtime Document prompt...",
        file=sys.stderr,
        flush=True,
    )
    base_env = os.environ
    eval_emo_embs = {
        e: embed_texts(
            embedder=args.embedder,
            model_path=args.model,
            texts=texts,
            prompt_mode="doc",
            base_env=base_env,
        )
        for e, texts in EVAL_EMOTIONS.items()
    }
    eval_aff_embs = {
        k: embed_texts(
            embedder=args.embedder,
            model_path=args.model,
            texts=texts,
            prompt_mode="doc",
            base_env=base_env,
        )
        for k, texts in EVAL_AFFECT.items()
    }

    candidates = [
        ("doc_contrastive", "doc", "", True),
        ("cls_contrastive", "raw", "task: classification | query: ", True),
        ("doc_centered", "doc", "", False),
    ]
    evaluated: list[CandidateResult] = []

    for name, mode, prefix, contrastive in candidates:
        train_emo_embs = {
            e: embed_texts(
                embedder=args.embedder,
                model_path=args.model,
                texts=texts,
                prompt_mode=mode,
                prefix=prefix,
                base_env=base_env,
            )
            for e, texts in TRAIN_EMOTIONS.items()
        }
        train_aff_embs = {
            k: embed_texts(
                embedder=args.embedder,
                model_path=args.model,
                texts=texts,
                prompt_mode=mode,
                prefix=prefix,
                base_env=base_env,
            )
            for k, texts in TRAIN_AFFECT_POLES.items()
        }
        centroids = build_centroids(
            train_emo_embs=train_emo_embs,
            train_aff_embs=train_aff_embs,
            contrastive_emotions=contrastive,
        )
        report = evaluate_centroids(
            centroids=centroids,
            eval_emo_embs=eval_emo_embs,
            eval_aff_embs=eval_aff_embs,
        )
        agg = score_report(report)
        print(f"\n=== Candidate: {name} (agg={agg:.4f}) ===", file=sys.stderr, flush=True)
        for d, m in report.items():
            print(
                f"  dim={d:3d}: emo_acc={m['emotion_acc']:.3f} "
                f"(margin={m['emotion_margin']:+.3f}) | "
                f"val={m['valence_acc']:.2f} (sep={m['valence_sep']:+.3f}) | "
                f"aro={m['arousal_acc']:.2f} (sep={m['arousal_sep']:+.3f}) | "
                f"goal={m['goal_acc']:.2f} (sep={m['goal_sep']:+.3f}) | "
                f"viol={m['violation_acc']:.2f} (sep={m['violation_sep']:+.3f})",
                file=sys.stderr,
                flush=True,
            )
        evaluated.append(CandidateResult(name=name, score=agg, centroids=centroids, report=report))

    best = select_best_candidate(evaluated)
    print(
        f"\nSelected best centroid set: {best.name} (agg={best.score:.4f})",
        file=sys.stderr,
        flush=True,
    )
    cpp = render_cpp(centroids=best.centroids, prompt_desc=f"selected={best.name}")
    args.out_cpp.parent.mkdir(parents=True, exist_ok=True)
    args.out_cpp.write_text(cpp, encoding="utf-8")
    print(f"Wrote {args.out_cpp}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
