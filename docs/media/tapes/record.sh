#!/bin/sh
# Record every README demo GIF, as a customer would see it.
#
#   sh docs/media/tapes/record.sh                  # every tape, `pip install oragon`
#   sh docs/media/tapes/record.sh chat speak       # just these
#   ORAGON_SPEC="oragon==0.1.10" sh docs/media/tapes/record.sh
#
# It needs vhs (https://github.com/charmbracelet/vhs; `brew install vhs`).
# It makes a fresh virtual environment in a temporary folder, installs
# ORAGON_SPEC there (default: oragon), copies demos/ in, and runs each demo
# once unrecorded so the engine and models are already on disk when the
# camera rolls. Then vhs records each tape to docs/media/<name>.gif. Your own
# home folder is used as usual, so models you already have are reused.
#
# Set DEMO_WAV to a recording of your own for the speech-to-text demo;
# without it, one is made with text to speech. Run it on a quiet machine:
# the GIFs show real timings.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
SPEC=${ORAGON_SPEC:-oragon}
PYTHON=${PYTHON:-python3}
ALL="chat structured decide documents transcribe speak voice-call bench"
TAPES=${*:-$ALL}
BENCH_URL=http://127.0.0.1:8080/v1

command -v vhs >/dev/null || { echo "vhs is not installed: brew install vhs" >&2; exit 2; }

ORAGON_DEMO_DIR=$(mktemp -d)
export ORAGON_DEMO_DIR
SERVER=
cleanup() {
    if [ -n "$SERVER" ]; then kill "$SERVER" 2>/dev/null || true; fi
    rm -rf "$ORAGON_DEMO_DIR"
}
trap cleanup EXIT INT TERM

echo "installing $SPEC in a fresh environment" >&2
"$PYTHON" -m venv "$ORAGON_DEMO_DIR/.venv"
"$ORAGON_DEMO_DIR/.venv/bin/pip" install -q --upgrade pip
"$ORAGON_DEMO_DIR/.venv/bin/pip" install -q "$SPEC"
cp "$HERE"/demos/*.py "$HERE"/demos/*.md "$ORAGON_DEMO_DIR/"
if [ -n "${DEMO_WAV:-}" ]; then cp "$DEMO_WAV" "$ORAGON_DEMO_DIR/meeting.wav"; fi

cd "$ORAGON_DEMO_DIR"
PY="$ORAGON_DEMO_DIR/.venv/bin/python"
case " $TAPES " in *" transcribe "*) "$PY" make_recording.py ;; esac
for tape in $TAPES; do
    script=$(echo "$tape" | tr - _).py
    if [ -f "$script" ]; then
        echo "warming up: $tape" >&2
        "$PY" "$script" >/dev/null
    fi
done
rm -f order.wav

for tape in $TAPES; do
    if [ "$tape" = bench ]; then
        # bench measures a running server: start one, and wait until it answers.
        "$ORAGON_DEMO_DIR/.venv/bin/oragon" serve qwen2.5-0.5b >/dev/null 2>&1 &
        SERVER=$!
        until curl -s -o /dev/null http://127.0.0.1:8080/v1/models; do sleep 1; done
        "$PY" -m oragon bench --base-url "$BENCH_URL" --concurrency 1 --requests 1 >/dev/null 2>&1 || true
    fi
    echo "recording: $tape" >&2
    (cd "$HERE" && vhs -q "$tape.tape")
    if [ "$tape" = bench ]; then
        kill "$SERVER" && wait "$SERVER" 2>/dev/null || true
        SERVER=
    fi
done
echo "done: $(cd "$HERE/.." && pwd)" >&2
