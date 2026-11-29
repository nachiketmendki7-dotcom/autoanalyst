# The sandbox image: a minimal Python with ONLY the data-science libraries
# the LLM's code is allowed to use. Built once, reused for every run.
FROM python:3.12-slim

# The pinned libraries are downloaded beforehand into sandbox/wheels/ (see
# run_all.sh), so the image is built offline: no internet needed, and every
# build gets exactly the same versions.
COPY requirements.txt /tmp/requirements.txt
COPY wheels/ /tmp/wheels/
RUN pip install --no-cache-dir --no-index --find-links /tmp/wheels -r /tmp/requirements.txt \
    && rm -rf /tmp/wheels /tmp/requirements.txt

# An ordinary, unprivileged user. The container never runs code as root.
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin sandbox \
    && mkdir -p /work /data /output \
    && chown sandbox:sandbox /output

USER sandbox
WORKDIR /tmp
ENV PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg
