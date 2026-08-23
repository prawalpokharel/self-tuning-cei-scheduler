"""Download the Microsoft Philly trace (CC-BY, msr-fiddle/philly-traces)
and extract the job log used by philly_adapter.py."""
import subprocess, os
URL = "https://media.githubusercontent.com/media/msr-fiddle/philly-traces/master/trace-data.tar.gz"
subprocess.run(["curl", "-L", "-o", "philly.tar.gz", URL], check=True)
subprocess.run(["tar", "xzf", "philly.tar.gz", "trace-data/cluster_job_log"], check=True)
os.remove("philly.tar.gz")
print("trace-data/cluster_job_log ready")
