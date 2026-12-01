FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
# Standard library only — nothing to install.
COPY main.py config.json ./

CMD ["python", "main.py", "demo"]
