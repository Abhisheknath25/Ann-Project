import sys
import subprocess
import os

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def main():
    print("=" * 60)
    print("🌸 IrisAI Neural Classifier Launcher 🌸")
    print("=" * 60)
    print("1. Launch Modern Web UI (Flask on http://127.0.0.1:5000)")
    print("2. Launch Streamlit Data Dashboard (on http://127.0.0.1:8501)")
    print("3. Retrain and Export Models (train_and_save.py)")
    print("=" * 60)

    mode = sys.argv[1] if len(sys.argv) > 1 else "1"
    
    if mode == "1" or mode == "flask" or mode == "web":
        print("\nStarting Modern Web Server on http://127.0.0.1:5000 ...")
        subprocess.run([sys.executable, "app.py"])
    elif mode == "2" or mode == "streamlit":
        print("\nStarting Streamlit Dashboard on http://127.0.0.1:8501 ...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"])
    elif mode == "3" or mode == "train":
        print("\nRetraining and saving models ...")
        subprocess.run([sys.executable, "train_and_save.py"])
    else:
        print(f"Unknown option '{mode}'. Running Flask web server by default.")
        subprocess.run([sys.executable, "app.py"])

if __name__ == "__main__":
    main()
