"""
Webcam coach for the static letters in data_midterm.

    source .venv/bin/activate
    python asl_coach_app.py

Press the round record button on the camera panel. The coach uses the setting
written by asl_coach_iterations.py (smoothing, z threshold, short persistence,
and the silence gate). Still photos are a second way to try the same rule.
"""
import argparse
import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import gradio as gr

from asl_coach_live import EXAMPLE_DIR, CoachSession, ensure_references, load_config

_SESSION = None


def _session():
    global _SESSION
    if _SESSION is None:
        refs, counts = ensure_references()
        policy = load_config()
        _SESSION = (CoachSession(refs, policy), counts, policy)
    return _SESSION


def stream_fn(frame, letter):
    session, _, _ = _session()
    return session.stream(frame, letter)


def still_fn(frame, letter):
    session, _, _ = _session()
    return session.still(frame, letter)


def build_demo():
    session, counts, policy = _session()
    letters = sorted(counts)
    measured = ""
    if policy.get("finger_ok") is not None and policy.get("false_alarm") is not None:
        measured = (
            f"Shipped rule `{policy['method']}`: on the leave-one-out photo test at 3% landmark noise, "
            f"it names the bent finger **{float(policy['finger_ok']):.1f}%** of the time and "
            f"false-alarms on **{float(policy['false_alarm']):.1f}%** of correct hands. "
            f"{policy.get('reason', '')}"
        )
    else:
        measured = (
            "coach_config.json does not have measurement numbers yet. "
            "Run `python asl_coach_iterations.py` to choose the false-alarm setting. "
            f"Until then the demo uses z ≥ {policy['z_thresh']} and {policy['persist_k']} agreeing frames."
        )
    counts_line = ", ".join(f"{letter} {counts[letter]}" for letter in letters)

    theme = gr.themes.Soft(primary_hue="green", neutral_hue="stone")
    css = """
    .hint-box textarea {
        font-size: 1.55rem !important;
        font-weight: 650 !important;
        line-height: 1.35 !important;
    }
    """
    with gr.Blocks(title="ASL Fingerspelling Coach", theme=theme, css=css) as demo:
        gr.Markdown(
            """
# ASL Fingerspelling Coach
Pick the letter you are practicing. The coach tells you what to fix, and it stays quiet when it cannot see your hand clearly.

1. Allow the camera.
2. Press the round record button on the camera panel.
3. Hold that letter's sign in view.
            """
        )
        letter = gr.Dropdown(choices=letters, value=letters[0], label="Target letter")
        with gr.Row():
            cam = gr.Image(
                sources=["webcam"],
                streaming=True,
                type="numpy",
                label="Camera",
                height=480,
                webcam_options=gr.WebcamOptions(
                    mirror=True,
                    constraints={
                        "video": {
                            "width": {"ideal": 960},
                            "height": {"ideal": 720},
                            "facingMode": "user",
                        }
                    },
                ),
            )
            annotated = gr.Image(label="Coach view", height=480, type="numpy")
        hint = gr.Textbox(label="Hint", lines=2, interactive=False, elem_classes=["hint-box"])
        status = gr.Textbox(label="Status", lines=1, interactive=False)
        cam.stream(
            stream_fn,
            inputs=[cam, letter],
            outputs=[annotated, hint, status],
            stream_every=0.12,
            show_progress="hidden",
            concurrency_limit=1,
        )
        gr.Markdown("### Check a still photo")
        gr.Markdown("Same rule as the camera. A photo is treated as a sign you are holding still.")
        with gr.Row():
            photo = gr.Image(type="numpy", label="Photo", sources=["upload"], height=360)
            photo_out = gr.Image(label="Coach view", height=360, type="numpy")
        check = gr.Button("Check this photo", variant="primary")
        check.click(still_fn, inputs=[photo, letter], outputs=[photo_out, hint, status])
        examples = []
        for name in letters:
            path = os.path.join(EXAMPLE_DIR, f"{name}.jpg")
            if os.path.exists(path):
                examples.append([path, name])
        if examples:
            gr.Examples(
                examples=examples,
                inputs=[photo, letter],
                outputs=[photo_out, hint, status],
                fn=still_fn,
                cache_examples=False,
                run_on_click=True,
                label="One reference photo per letter",
            )
        with gr.Accordion("How this demo was tuned", open=False):
            gr.Markdown(measured)
            gr.Markdown(
                f"References are your own photos ({counts_line}). "
                "J and Z are motion letters, so they are not in this demo."
            )
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    demo = build_demo()
    demo.queue()
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        inbrowser=not args.no_browser,
        show_error=True,
    )


if __name__ == "__main__":
    main()
