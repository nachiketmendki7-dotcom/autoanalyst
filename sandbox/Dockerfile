# The sandbox image: a minimal Python with ONLY the data-science libraries
# the LLM's code is allowed to use. Built once, reused for every run.
FROM python:3.12-slim

# Pinned versions = every run uses exactly the same libraries (reproducible).
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# An ordinary, unprivileged user. The container never runs code as root.
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin sandbox \
    && mkdir -p /work /data /output \
    && chown sandbox:sandbox /output

USER sandbox
WORKDIR /tmp
ENV PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg
