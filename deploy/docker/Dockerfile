# `oragon serve` in a container.
#
#   docker build -t oragon deploy/docker
#   docker run -p 8080:8080 -v oragon-models:/models \
#     -e ORAGON_AUTH_TOKEN=change-me -e ORAGON_LICENSE_KEY=your-account-key oragon
#
# A container has no stable machine identity, so it needs your account key
# (a free account works) from the start: create one with `oragon signup`.
# The engine also needs an agreement to its usage counts (docs/your-data.md):
# the key of an account that agreed is enough, or add `-e ORAGON_CHECKIN=1`.
# Mount /models so a model is downloaded once, not on every start.

# The Linux packages need a recent system library (Debian 13 or newer).
FROM python:3.12-slim-trixie

RUN pip install --no-cache-dir oragon

ENV ORAGON_MODEL_DIR=/models \
    ORAGON_MODEL=qwen2.5-1.5b
VOLUME /models
EXPOSE 8080

# ORAGON_AUTH_TOKEN must be set: serving on a network address without a
# token is refused at startup.
CMD ["sh", "-c", "exec oragon serve \"$ORAGON_MODEL\" --host 0.0.0.0 --port 8080"]
