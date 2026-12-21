FROM python:3.12-slim

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

RUN mkdir -p /host_src /workspace && chmod 777 /workspace

ENTRYPOINT ["/bin/bash", "-c", "cp -f /host_src/*.py /workspace/ 2>/dev/null || true; exec python -u /workspace/host_src/agent.py \"$@\"", "--"]