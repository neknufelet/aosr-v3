"""把網頁記下的那一筆（argv／env／cwd）照網頁 systemd 的寫法開成獨立服務；服務名換成 e4- 開頭，不讓網頁當成自己的。"""
import json
import subprocess
import sys

record = json.load(open(sys.argv[1]))[0]
unit = sys.argv[2]
command = ["systemd-run", "--user", f"--unit={unit}", "--quiet",
           "-p", "MemoryMax=32G", "-p", "OOMPolicy=continue", "-p", "KillMode=mixed",
           f"--working-directory={record['cwd']}", *(f"--setenv={k}={v}" for k, v in sorted(record["env"].items())),
           "--", *record["argv"]]
print(" ".join(command[:12]), "...")
subprocess.run(command, check=True)
