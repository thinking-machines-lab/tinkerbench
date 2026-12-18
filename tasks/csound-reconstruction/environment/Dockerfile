# The base layers that every TinkerBench task image starts from: a pinned Python image, the
# hash-locked packages, the tokenizers baked for offline use, the docs and the gateway.
ARG PYTHON_IMAGE=python:3.12-slim@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1
ARG SOURCE_DATE_EPOCH=1735689600

FROM ${PYTHON_IMAGE} AS packages
# With SOURCE_DATE_EPOCH set, Python writes .pyc files with a hash of the source, not a time.
ARG SOURCE_DATE_EPOCH
# Some runners reach the package hosts over TLS only, so apt uses HTTPS. The logs and the
# ldconfig cache hold the build time, so they go.
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/*.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl git procps ripgrep tmux \
    && rm -rf /var/lib/apt/lists/* /var/log/apt /var/log/dpkg.log /var/log/alternatives.log \
        /var/cache/ldconfig/aux-cache
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

FROM packages AS tokenizers
ENV HF_HOME=/opt/hf-cache
COPY bake.py tokenizers.json /tmp/
# The download logs and lock files are not needed offline, and the logs hold the build time.
RUN python /tmp/bake.py /tmp/tokenizers.json && rm -rf /opt/hf-cache/xet /opt/hf-cache/hub/.locks

FROM packages AS final
ARG SOURCE_DATE_EPOCH
ENV HF_HOME=/opt/hf-cache \
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_CACHE=/tmp/hf-datasets \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TINKER_TELEMETRY=0

COPY --from=tokenizers /opt/hf-cache /opt/hf-cache
COPY docs/ /usr/share/doc/tinker/
COPY --chmod=0755 tinker-usage /usr/local/bin/tinker-usage
# The sandbox starts each process with a soft limit of 1,024 open files, and about 1,000 parallel
# requests of the SDK need more. Harbor starts the commands of other users with su, and the PAM
# limits module of su raises their soft limit to 65,536, at most to the hard limit. Root keeps
# its limits. The file is for root only.
RUN grep -Eq '^session[[:space:]]+required[[:space:]]+pam_limits.so' /etc/pam.d/su \
    && install -m 0600 -o root -g root /dev/null /etc/security/limits.d/nofile.conf \
    && echo "* soft nofile 65536" > /etc/security/limits.d/nofile.conf

# The gateway runs as root and holds the API key. Nothing outside root may read it.
COPY proxy/ /opt/tinker-proxy/gateway/
COPY proxy-entry.py /opt/tinker-proxy/proxy.py
RUN chown -R root:root /opt/tinker-proxy && chmod -R go-rwx /opt/tinker-proxy \
    && install -d -m 0700 -o root -g root /etc/tinker-proxy /var/lib/tinker-proxy \
    && install -d -m 0755 -o root -g root /run/tinker

# The agent runs as this user: tasks set `[agent].user = "agent"`. Root stays the default user,
# because Harbor starts the other users from root (on Modal with `su`). No program needs a set-user
# or set-group bit: root runs su, and the agent has no password to use the others.
RUN useradd --create-home --uid 1000 --shell /bin/bash agent \
    && install -d -m 0755 -o agent -g agent /app \
    && find / -xdev \( -path /proc -o -path /sys \) -prune -o -type f -perm /6000 \
        -exec chmod u-s,g-s {} +
WORKDIR /app

# Everyone can read the docs; the modes do not depend on the checkout. One file time for
# everything the agent can read, so no file shows when it was made.
RUN chmod -R u=rwX,go=rX /usr/share/doc/tinker && chmod -R go-w /opt/hf-cache \
    && find /app /usr/share/doc/tinker /opt/hf-cache /usr/local/bin/tinker-usage \
        /etc/security/limits.d/nofile.conf \
        -exec touch -h -d "@${SOURCE_DATE_EPOCH}" {} +

COPY extras/ /tmp/extras/
RUN bash /tmp/extras/install.sh && rm -rf /tmp/extras
# The clips were made with this build of Csound; another build can give other samples.
RUN [ "$(dpkg-query -W -f '${Version}\n' csound libcsound64-6.0 | sort -u)" = "1:6.18.1+dfsg-4" ]
RUN apt-get update && apt-get install -y --no-install-recommends iproute2 \
    && rm -rf /var/lib/apt/lists/* /var/log/apt /var/log/dpkg.log /var/log/alternatives.log /var/cache/ldconfig/aux-cache \
    && command -v ip && ip -V
# The HTML manual of Csound 6.18.0 (GNU FDL 1.2 or later). Its notice is html/copying.txt and its
# licence html/examples/fdl.txt.
RUN curl -fsSL --retry 5 -o /tmp/manual.zip \
        https://github.com/csound/manual/releases/download/6.18.0/Csound6.18.0_manual_html.zip \
    && echo "89e1394fda95785596f3b38c390551bad6f8946b2bf1c6fe2ce96a088da46961  /tmp/manual.zip" \
        | sha256sum -c - \
    && python3 -c "import zipfile; zipfile.ZipFile('/tmp/manual.zip').extractall('/usr/share/doc/csound-manual')" \
    && rm /tmp/manual.zip \
    && chmod -R u=rwX,go=rX /usr/share/doc/csound-manual \
    && find /usr/share/doc/csound-manual -exec touch -h -d "@${SOURCE_DATE_EPOCH}" {} +
# Idle OpenBLAS threads of numpy slow down renders that run in parallel.
ENV OPENBLAS_NUM_THREADS=1
COPY --chown=agent:agent workspace/ /app/
COPY --chown=agent:agent base_models.yaml /app/base_models.yaml
RUN chmod -R u=rwX,go=rX /app && find /app -exec touch -h -d "@${SOURCE_DATE_EPOCH}" {} +
