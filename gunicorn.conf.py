bind         = "0.0.0.0:8000"
workers      = 2
worker_class = "sync"
preload_app  = True
timeout      = 120
accesslog    = "-"
errorlog     = "-"
capture_output = True
```

---

**`.dockerignore`:**
```
faces/
venv/
__pycache__/
*.pyc
*.db
logs/
data/
.git/
.gitignore
scripts/