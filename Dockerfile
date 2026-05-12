FROM python:3.11-slim

WORKDIR /workspace

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Устанавливаем kernel для Jupyter
RUN python -m ipykernel install --user --name=python3 --display-name "Python 3.11"

EXPOSE 8888

CMD ["jupyter", "lab", \
     "--ip=0.0.0.0", \
     "--port=8888", \
     "--no-browser", \
     "--allow-root", \
     "--NotebookApp.token=epiwatch", \
     "--NotebookApp.notebook_dir=/workspace"]
