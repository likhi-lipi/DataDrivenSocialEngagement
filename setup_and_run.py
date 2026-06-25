"""
Run this first to set up and execute the full pipeline.
    python setup_and_run.py
Then launch dashboard:
    streamlit run dashboard/app.py
"""
import subprocess, sys

pkgs = ["pandas","numpy","scikit-learn","nltk","textblob",
        "matplotlib","seaborn","plotly","streamlit","scipy"]

print("Installing dependencies...")
for pkg in pkgs:
    subprocess.check_call([sys.executable,"-m","pip","install",pkg,
                           "--break-system-packages","-q"])

print("\nRunning full pipeline...")
subprocess.check_call([sys.executable, "main.py"])
print("\nDone! Launch dashboard with:  streamlit run dashboard/app.py")
