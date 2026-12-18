# Federated Learning Network Analytics

The Streamlit Community Cloud entry point is the root-level `app.py`. It runs
the application in `project/app.py` and loads the trained model from
`project/artifacts/`.

## Run locally (Windows PowerShell)

Run from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501`. The trained model, metrics, and test predictions
are included under `project/artifacts/`, so the dashboard is ready on startup.
To retrain the models and regenerate those files:

```powershell
python project\federated_learning.py
```

## Deploy on Streamlit Community Cloud

Configure the app with:

- Repository: `dhatrikorakuti/Federated-Learning-Network-Analytics`
- Branch: `main`
- Main file path: `app.py`

The root `requirements.txt` contains the deployment dependencies. Set app
visibility to **Public** in Streamlit Community Cloud if visitors should access
the URL without signing in. Private apps redirect visitors to Streamlit
authentication.

For the complete workflow, tests, and model details, see
[project/README.md](project/README.md).

## Original analysis

The original notebook and EDA visualizations are preserved in the repository.
[Open the notebook in Google Colab](https://colab.research.google.com/github/dhatrikorakuti/Federated-Learning-Network-Analytics/blob/main/project/Federated_Learning_5G_EDA.ipynb).
